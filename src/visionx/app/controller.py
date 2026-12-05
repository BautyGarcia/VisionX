"""Controlador de pedidos: de una frase a un modo activo, con vigencia y cancelación (T07).

Reglas (TECNICO T07):
- Cada orden recibe un request_id nuevo. Una orden nueva invalida la anterior: se cancela su
  audio pendiente y su modo deja de producir resultados.
- Cada orden vence a los `deadlines_s[modo]` segundos: si para entonces no empezó a responder,
  no habla más; si la respuesta ya suena, termina (con un tope, `AudioOutput.answer_grace_s`).
- Cancelar no depende del modo: corta todo el audio cancelable y deja el controlador inactivo.
- Una frase que necesita aclaración se responde sin cancelar lo que estaba en curso.

- Elegir ("la de la izquierda") no es una orden nueva: se entrega al modo activo si sabe
  elegir (buscar, con varios iguales a la vista). Sin nada para elegir, se dice.

Qué hace cada modo lo implementan T09 (buscar/distancia), T10 (leer) y T11 (describir) como
`ModeHandler`. Mientras no estén, el controlador avisa que la función no está disponible.
Los modos reciben una vista (`modes.common.View`): lo último visto (frame + detección, sin
esperar profundidad) y lo último medido (unión con profundidad del mismo frame).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from visionx.shared.clock import Clock, MonotonicClock
from visionx.shared.contracts import AudioEvent, Command, FrameKey, Mode, Priority
from visionx.shared.interfaces import AudioSink
from visionx.voice.commands import (
    CANCEL,
    DETAIL,
    END_SEARCH,
    EXPAND,
    FOUND,
    INTRO,
    NO,
    REPEAT,
    VOICE,
    YES,
    CommandParser,
    Interpretation,
    acknowledgement,
    clean,
)

EXPIRED_REPEAT = "Ya no está vigente. Pedilo de nuevo."
MORE_OFFER = "¿Querés más detalle?"  # = assistant.core.MORE_OFFER (sin importar el asistente)


@dataclass(frozen=True, slots=True)
class Say:
    """Algo que decir; vigencia opcional del hecho en el reloj monotónico local."""

    text_or_sound: str
    priority: Priority = Priority.SHORT
    cancelable: bool = True
    valid_until_ns: int | None = None
    fact_received_ns: int | None = None
    frame: FrameKey | None = None
    # Reemplaza lo que esté sonando o pendiente del mismo pedido (guía que quedó vieja).
    replace: bool = False


class ModeHandler(Protocol):
    """Comportamiento de un modo. `view` es lo último observado (modes.common.View)."""

    def start(self, command: Command, view: Any, now_ns: int) -> list[Say]: ...

    def tick(self, command: Command, view: Any, now_ns: int) -> tuple[list[Say], bool]:
        """(qué decir, terminó)."""
        ...


class UnavailableHandler:
    """Modo todavía no implementado: lo dice y termina, sin inventar una respuesta."""

    def start(self, command: Command, view: Any, now_ns: int) -> list[Say]:
        return [Say("Esa función todavía no está disponible.")]

    def tick(self, command: Command, view: Any, now_ns: int) -> tuple[list[Say], bool]:
        return [], True


class Controller:
    def __init__(
        self,
        parser: CommandParser,
        output: AudioSink,
        *,
        latest_view: Callable[[], Any] = lambda: None,
        handlers: dict[Mode, ModeHandler] | None = None,
        deadlines_s: dict[str, float] | None = None,
        clock: Clock | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        watchers: list[Any] | None = None,
        calibrate: Callable[[float, Any, int], list[str]] | None = None,
        intro: Callable[[], list[str]] | None = None,
        preferences: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.parser = parser
        # Observadores fuera de las órdenes (p. ej. app.camera_status): observe(view, now) ->
        # list[Say]. Hablan con un request_id propio: no cortan ni vencen con el modo activo.
        self.watchers = list(watchers or [])
        # «Calibrar distancia» (app.calibrate): (metros, vista, ahora) -> frases.
        self.calibrate = calibrate
        # «Hola VisionX»: la presentación (app); sin ella, una corta por defecto.
        self.intro = intro
        # «Hablá más rápido», «respuestas más cortas» (app): "voz:rapido" -> frases.
        self.preferences = preferences
        self._awaiting_height_ns: int | None = None  # se preguntó la altura: vale un número suelto
        # «¿Querés más detalle?»: hasta cuándo un «sí» pide ampliar la respuesta anterior.
        self._offer_until_ns: int | None = None
        self.offer_s = 15.0
        self.output = output
        self.latest_view = latest_view
        self.handlers = handlers or {}
        self._audio_request_id: int | None = None
        self._audio_deadline_ns: int | None = None
        self._extra_audio_ids: set[int] = set()
        self.deadlines_s = deadlines_s or {}
        self.clock = clock or MonotonicClock()
        self._on_event = on_event or (lambda kind, data: None)
        self._lock = threading.RLock()
        self._next_id = 0
        self.active: Command | None = None
        self.last_spoken: str | None = None
        self._last_spoken_valid_until_ns: int | None = None
        self._last_spoken_deadline_ns: int | None = None
        self._last_spoken_fact_received_ns: int | None = None
        self._last_spoken_frame: FrameKey | None = None
        self.history: list[tuple[Command | None, Interpretation]] = []

    # -- entrada -----------------------------------------------------------------------------

    def handle_text(self, utterance: str) -> Interpretation:
        """Frase del STT o del teclado."""
        interp = self.parser.parse(utterance)
        self.handle(interp)
        return interp

    def handle(self, interp: Interpretation) -> Command | None:
        with self._lock:
            now = self.clock.now_ns()
            order = {
                "texto": interp.utterance,
                "modo": interp.mode,
                "objetivo": interp.target,
                "regla": interp.rule,
                "aclaracion": interp.reply,
                "request_id": None,
                "issued_ns": now,
                "deadline_ns": None,
            }
            if interp.mode is Mode.CONTROL and interp.target == CANCEL:
                order["request_id"] = self._audio_request_id
                self._on_event("orden", order)
                self.cancel()
                self.history.append((None, interp))
                return None
            searching = self.active is not None and self.active.mode is Mode.SEARCH
            if (
                searching
                and interp.mode is Mode.SEARCH
                and clean(interp.utterance).split()[:1] == ["encontre"]
                and interp.target in (None, self.active.target)  # type: ignore[union-attr]
            ):
                # «Encontré la taza» mientras se busca la taza: la encontró, no «buscá».
                interp = Interpretation(interp.utterance, Mode.CONTROL, FOUND, "encontrado")
                order.update(modo=interp.mode, objetivo=FOUND, regla=interp.rule)
            if interp.mode is Mode.CONTROL and interp.target in (FOUND, END_SEARCH):
                rid = self._new_id()
                order["request_id"] = rid
                self._on_event("orden", order)
                if searching:
                    ended = self.active
                    assert ended is not None
                    name = self.parser.catalog.spoken(ended.target) if ended.target else ""
                    if self._audio_request_id is not None:
                        self.output.cancel(self._audio_request_id)
                    self._cancel_repeats()
                    self._cancel_handler()
                    self.active = None
                    self._on_event(
                        "terminado", {"request_id": ended.request_id, "motivo": interp.rule}
                    )
                    text = f"Listo, terminé de buscar {name}." if name else "Listo."
                else:
                    text = "No estoy buscando nada ahora."
                self._say(Say(text), rid, now)
                self.history.append((None, interp))
                return None
            if interp.mode is Mode.CONTROL and interp.target == REPEAT:
                repeat_id = self._new_id()
                order.update(request_id=repeat_id, deadline_ns=self._last_spoken_deadline_ns)
                self._on_event("orden", order)
                deadline = self._last_spoken_deadline_ns
                if self.last_spoken and (deadline is None or now < deadline):
                    self._extra_audio_ids.add(repeat_id)
                    self._say(
                        Say(
                            self.last_spoken,
                            valid_until_ns=self._last_spoken_valid_until_ns,
                            fact_received_ns=self._last_spoken_fact_received_ns,
                            frame=self._last_spoken_frame,
                        ),
                        repeat_id,
                        now,
                        remember=False,
                        deadline=deadline,
                    )
                elif self.last_spoken:
                    # Vencida: no se repite un hecho viejo como si fuera actual, pero tampoco
                    # se deja a la persona en silencio.
                    self._say(Say(EXPIRED_REPEAT), repeat_id, now, remember=False)
                self.history.append((None, interp))
                return None
            from visionx.modes import body

            if interp.mode is Mode.CONTROL and interp.target in (YES, NO):
                offered = self._offer_open(now)
                self._offer_until_ns = None
                if not offered:
                    self._on_event("orden", order)  # un «sí» suelto: no hay nada que ampliar
                    self.history.append((None, interp))
                    return None
                if interp.target == NO:
                    rid = self._new_id()
                    order["request_id"] = rid
                    self._on_event("orden", order)
                    self._say(Say("Dale."), rid, now, remember=False)
                    self.history.append((None, interp))
                    return None
                # «Sí»: Claude amplía su respuesta anterior (recuerda la conversación).
                interp = Interpretation(interp.utterance, Mode.DESCRIBE, EXPAND, "mas-detalle")
                order.update(modo=interp.mode, objetivo=interp.target, regla=interp.rule)

            if (
                self._awaiting_height_ns is not None
                and now - self._awaiting_height_ns < 30e9
                and interp.target != CANCEL
                and not (interp.ok and interp.mode is not None and interp.mode is not Mode.DESCRIBE)
            ):
                # Respuesta a «¿cuánto medís?»: «1,75», «un metro setenta».
                h = body.parse_height(interp.utterance)
                if h is not None:
                    interp = Interpretation(
                        interp.utterance, Mode.CONTROL, f"altura:{h:g}", "altura"
                    )
                    order.update(modo=interp.mode, objetivo=interp.target, regla=interp.rule)
            if interp.mode is Mode.CONTROL and interp.target == INTRO:
                rid = self._new_id()
                order["request_id"] = rid
                self._on_event("orden", order)
                if self._audio_request_id is not None:
                    self.output.cancel(self._audio_request_id)
                phrases = (
                    self.intro()
                    if self.intro is not None
                    else [
                        "Hola, soy VisionX. Puedo buscar cosas, decirte a qué distancia "
                        "están, leer y describir lo que tenés adelante."
                    ]
                )
                for phrase in phrases:
                    self._say(Say(phrase), rid, now, remember=False)
                self._awaiting_height_ns = None if body.current().height_known else now
                self._audio_request_id = rid
                self.history.append((None, interp))
                return None
            if interp.mode is Mode.CONTROL and (interp.target or "").startswith(
                (f"{VOICE}:", f"{DETAIL}:")
            ):
                rid = self._new_id()
                order["request_id"] = rid
                self._on_event("orden", order)
                phrases = (
                    self.preferences(interp.target)
                    if self.preferences is not None
                    else ["Eso todavía no se puede cambiar."]
                )
                self._on_event("preferencia", {"request_id": rid, "cambio": interp.target})
                for phrase in phrases:
                    self._say(Say(phrase), rid, now)
                self.history.append((None, interp))
                return None
            if interp.mode is Mode.CONTROL and (interp.target or "").startswith("altura:"):
                rid = self._new_id()
                order["request_id"] = rid
                self._on_event("orden", order)
                h = float(interp.target.split(":", 1)[1])
                body.set_height(h)
                self._awaiting_height_ns = None
                said = f"{h:.2f}".rstrip("0").rstrip(".").replace(".", ",")
                self._on_event("altura", {"request_id": rid, "altura_m": h})
                self._say(Say(f"Listo, medís {said} metros. Lo uso para decirte a qué altura "
                              "están las cosas."), rid, now)  # fmt: skip
                self.history.append((None, interp))
                return None
            if interp.mode is Mode.CONTROL and (interp.target or "").startswith("calibrar:"):
                calib_id = self._new_id()
                order["request_id"] = calib_id
                self._on_event("orden", order)
                z_m = float(interp.target.split(":", 1)[1])
                phrases = (
                    self.calibrate(z_m, self.latest_view(), now)
                    if self.calibrate is not None
                    else ["Calibrar no está disponible."]
                )
                self._on_event("calibrar", {"request_id": calib_id, "z_m": z_m, "dice": phrases})
                for phrase in phrases:
                    self._say(Say(phrase), calib_id, now)
                self.history.append((None, interp))
                return None
            active_handler = self.handlers.get(self.active.mode) if self.active else None
            awaiting = getattr(active_handler, "awaiting_choice", None)
            if (
                awaiting is not None
                and awaiting()
                and interp.rule in ("pregunta", "sin-regla")
                and len(interp.utterance.split()) <= 8
            ):
                # «la verde», «la de la mesa»: elige entre las opciones que se describieron.
                interp = Interpretation(
                    interp.utterance, Mode.CHOOSE, interp.utterance.strip(), "elegir-por-como-es"
                )
                order.update(modo=Mode.CHOOSE, objetivo=interp.target, regla=interp.rule)
            if not interp.ok:
                self._on_event("orden", order)
                # Aclarar no interrumpe lo que estaba en curso (puede ser un error del STT).
                self._say(Say(interp.reply or "No entendí."), self._new_id(), now)
                self.history.append((None, interp))
                return None
            if interp.mode is Mode.CHOOSE:
                if self.active is not None:
                    order.update(
                        request_id=self.active.request_id,
                        issued_ns=self.active.issued_ns,
                        deadline_ns=self.active.deadline_ns,
                    )
                self._on_event("orden", order)
                # Elegir completa la orden activa; no la reemplaza ni le cambia la vigencia.
                active = self.active
                handler = self.handlers.get(active.mode) if active is not None else None
                choose = getattr(handler, "choose", None)
                if active is None or choose is None:
                    self._say(Say("No hay nada para elegir ahora."), self._new_id(), now)
                else:
                    for say in choose(active, interp.target, self.latest_view(), now):
                        self._say(say, active.request_id, now)
                self.history.append((None, interp))
                return None

            if self._audio_request_id is not None:
                # También si el handler terminó pero su último bloque sigue sonando.
                self.output.cancel(self._audio_request_id)
            self._cancel_repeats()
            self._cancel_handler()
            request_id = self._new_id()
            deadline_s = self.deadlines_s.get(interp.mode.value)  # type: ignore[union-attr]
            deadline = now + int(deadline_s * 1e9) if deadline_s else None
            command = interp.to_command(request_id, now, deadline)
            order.update(
                request_id=request_id, issued_ns=command.issued_ns, deadline_ns=command.deadline_ns
            )
            self._on_event("orden", order)
            self.active = command
            self._audio_request_id = request_id
            self._audio_deadline_ns = deadline
            self.history.append((command, interp))
            ack = acknowledgement(interp, self.parser.catalog)
            if command.mode is Mode.DISTANCE:
                # La respuesta ya nombra el objeto ("Taza a la izquierda, a 1,1 metros"): decir
                # antes "Mido la distancia a taza." la demoraba ~2 s (se ve en las demos de T09).
                # Un sonido corto confirma que se entendió sin hacer esperar el número.
                ack = "sonido:ok"
            if ack:
                note_ack = getattr(self.output, "note_ack", None)
                if note_ack is not None:
                    note_ack(request_id, ack)
                self._say(Say(ack), request_id, now)
            handler = self.handlers.get(command.mode, UnavailableHandler())
            for say in handler.start(command, self.latest_view(), now):
                self._say(say, request_id, now)
            return command

    def announce(self, text: str) -> None:
        """Algo que dice la app por su cuenta (p. ej. pedir la altura al arrancar)."""
        with self._lock:
            self._say(Say(text), self._new_id(), self.clock.now_ns(), remember=False)

    def cancel(self) -> None:
        """El botón de cancelar (o la orden "cancelar")."""
        with self._lock:
            self.output.cancel_all()
            self._extra_audio_ids.clear()
            self._audio_deadline_ns = None
            previous = self.active
            self._cancel_handler()
            self.active = None
            self._on_event(
                "cancelado",
                {"request_id": previous.request_id if previous else self._audio_request_id},
            )
            self.output.submit(
                AudioEvent(self._new_id(), Priority.SHORT, "sonido:cancelado", self.clock.now_ns())
            )

    def tick(self) -> None:
        """Llamar periódicamente (por ejemplo, en cada cuadro del dashboard)."""
        with self._lock:
            now = self.clock.now_ns()
            if self._audio_deadline_ns is not None and now >= self._past_deadline(
                self._audio_request_id, self._audio_deadline_ns
            ):
                # Vencida sin haber empezado a responder (o pasada la gracia): se descarta lo
                # pendiente. Si la respuesta ya suena, termina (ver AudioOutput.answer_grace_s).
                self.output.cancel(self._audio_request_id)
                self._cancel_repeats()
                self._audio_deadline_ns = None
            view = self.latest_view()
            # Hook liviano: LEER conserva capturas previas aun sin una orden activa.
            # Cálculo de nitidez/modelos quedan fuera del lock, en su worker.
            for observer in self.handlers.values():
                observe = getattr(observer, "observe", None)
                if observe is not None:
                    observe(view, now)
            for watcher in self.watchers:
                if hasattr(watcher, "active_mode"):
                    watcher.active_mode = self.active.mode.value if self.active else None
                if hasattr(watcher, "active_target"):
                    watcher.active_target = self.active.target if self.active else None
                for say in watcher.observe(view, now):
                    request_id = self._new_id()
                    self._on_event("aviso", {"request_id": request_id, "texto": say.text_or_sound})
                    self._say(say, request_id, now)
            command = self.active
            if command is None:
                return
            if command.deadline_ns is not None and now >= self._past_deadline(
                command.request_id, command.deadline_ns
            ):
                self._cancel_handler()
                self.active = None
                self._on_event("vencido", {"request_id": command.request_id})
                return
            handler = self.handlers.get(command.mode, UnavailableHandler())
            says, done = handler.tick(command, view, now)
            for say in says:
                self._say(say, command.request_id, now)
            if done:
                self.active = None
                self._on_event("terminado", {"request_id": command.request_id})

    # -- interno ---------------------------------------------------------------------------

    def _past_deadline(self, request_id: int | None, deadline_ns: int) -> int:
        """Cuándo vence de verdad: el plazo, o el plazo + la gracia si ya empezó a responder."""
        answering = getattr(self.output, "answering", None)
        if answering is not None and answering(request_id):
            return deadline_ns + int(getattr(self.output, "answer_grace_s", 0.0) * 1e9)
        return deadline_ns

    def _cancel_handler(self) -> None:
        """Hook opcional: invalidar selección/trabajo pendiente sin esperar inferencia."""
        if self.active is not None:
            precise = getattr(self.latest_view(), "precise", None)
            if precise is not None:
                precise.cancel(self.active.request_id)
            cancel = getattr(self.handlers.get(self.active.mode), "cancel", None)
            if cancel is not None:
                cancel()

    def close(self) -> None:
        """Cerrar workers de modos al salir de la aplicación, sin esperar OCR nativo."""
        with self._lock:
            if self._audio_request_id is not None:
                self.output.cancel(self._audio_request_id)
            self._cancel_repeats()
            self._cancel_handler()
            self.active = None
            for handler in self.handlers.values():
                close = getattr(handler, "close", None)
                if close is not None:
                    close()

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _cancel_repeats(self) -> None:
        for request_id in self._extra_audio_ids:
            self.output.cancel(request_id)
        self._extra_audio_ids.clear()

    def _offer_open(self, now: int) -> bool:
        """¿Un «sí» o un «no» contestan ahora a «¿Querés más detalle?»?

        La ventana cuenta desde que la pregunta terminó de sonar, no desde que entró a la cola:
        va detrás de la respuesta, que puede tardar 10 s o más en decirse. Mientras todavía no
        sonó (o está sonando), la ventana sigue abierta.
        """
        if self._offer_until_ns is None:
            return False
        records = getattr(self.output, "records", None)
        if records is not None:
            offer = next((r for r in reversed(records) if r.text_or_sound == MORE_OFFER), None)
            if offer is not None:
                if offer.ended_ns is None:
                    return True
                # El fin de la pregunta está en el reloj de la salida de audio.
                clock = getattr(self.output, "clock", self.clock)
                return clock.now_ns() <= offer.ended_ns + int(self.offer_s * 1e9)
        return now <= self._offer_until_ns

    def _say(
        self,
        say: Say,
        request_id: int,
        now: int,
        *,
        remember: bool = True,
        deadline: int | None = None,
    ) -> None:
        if not say.text_or_sound:
            return
        if self.active is not None and self.active.request_id == request_id:
            deadline = self.active.deadline_ns
        if deadline is not None and now > deadline:
            # Tramo que llega vencido: solo si la respuesta ya suena (plazo + gracia).
            deadline = self._past_deadline(request_id, deadline)
            if now > deadline:
                return
        if say.text_or_sound == MORE_OFFER:  # abre la ventana del «sí» (ver _offer_open)
            self._offer_until_ns = now + int(self.offer_s * 1e9)
        if say.replace:
            self.output.cancel(request_id)
            self._on_event("reemplazo", {"request_id": request_id, "texto": say.text_or_sound})
        self.output.submit(
            AudioEvent(
                request_id,
                say.priority,
                say.text_or_sound,
                created_ns=now,
                deadline_ns=deadline,
                cancelable=say.cancelable,
                valid_until_ns=say.valid_until_ns,
                fact_received_ns=say.fact_received_ns,
                frame=say.frame,
            )
        )
        if remember and not say.text_or_sound.startswith("sonido:"):
            self.last_spoken = say.text_or_sound
            # Repetir una guía no rejuvenece el hecho que la originó.
            self._last_spoken_valid_until_ns = say.valid_until_ns
            self._last_spoken_deadline_ns = deadline
            self._last_spoken_fact_received_ns = say.fact_received_ns
            self._last_spoken_frame = say.frame
