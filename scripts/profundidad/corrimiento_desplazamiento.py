"""Prototipo: el corrimiento de disparidad medido con un desplazamiento (PLAN-CIERRE §0.3, paso 1).

Uso (Mac, MPS; una corrida de PyTorch por vez):

    uv run python scripts/profundidad/corrimiento_desplazamiento.py dev-1114-buscar-a \
        dev-1114-buscar-b dev-1114-buscar-c dev-1114-acercarse-1 dev-1114-acercarse-2 \
        dev-1114-acercarse-3 --por-clip 15 --movimiento-con perfil   # o tablero (techo)

Necesita `recordings/<clip>/` y el perfil local `configs/camaras/locales/camara-desconocida-2.yaml`
(fuera de Git). Escribe `outputs/corrimiento/<fecha>-mov-<variante>/` (tramos, resumen y puntos).

Para cada clip con la cámara en movimiento:
1. Se rectifica con el perfil de «Cámara nueva» (la ELP tratada como desconocida) y se alinea el
   ojo derecho con el clásico, como en la app y en `bench evaluar --camara`.
2. Se eligen pares de cuadros del ojo izquierdo (t, t+s) con paralaje de traslación suficiente.
   Con la matriz esencial (K del perfil) sale el movimiento y, triangulando, 1/Z de cada punto
   salvo un factor de escala.
3. CREStereo preciso da la disparidad del perfil d en esos puntos (cuadro t). Se ajusta
   d = a·(1/Z_mov) + c: la ordenada c es el corrimiento (px a 1920).
4. Verdad: el mismo ajuste con 1/Z del tablero (calibración propia) en los mismos puntos.

Criterio escrito antes de medir (§0.3): |c_mov − c_tablero| ≤ 0,3 px a 1920 en la mediana de los
tramos.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from visionx.calibration import StereoCalibration
from visionx.calibration.models import project, undistort_points
from visionx.camera.perfiles import calibracion_de, cargar_perfiles
from visionx.camera.rectified import RectifiedSource
from visionx.camera.replay import ReplaySource
from visionx.shared.config import ROOT, load_config

ANCHO_REF = 1920  # el corrimiento se informa en px a 1920 (como en PLAN-CIERRE)


def leer(folder: Path, cal, ids: set[int] | None, cada: int = 1):
    """Cuadros rectificados con `cal`: todos los `cada`-ésimos, o solo los de `ids`."""
    src = RectifiedSource(ReplaySource(folder), cal)
    i = 0
    while (f := src.read()) is not None:
        if (ids is None and i % cada == 0) or (ids is not None and f.frame_id in ids):
            yield i, f
        i += 1
    src.close()


def rasgos(img: np.ndarray, q: float, sift):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
    return sift.detectAndCompute(g, None)


def movimiento(k1, d1, k2, d2, K: np.ndarray, bf):
    """Puntos del cuadro 1 (px de K), 1/Z salvo escala y paralaje mediano (grados), o None."""
    if d1 is None or d2 is None or len(k1) < 80 or len(k2) < 80:
        return None
    buenos = [m for m, n in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2)
              if m.distance < 0.75 * n.distance]  # fmt: skip
    if len(buenos) < 80:
        return None
    p1 = np.float64([k1[m.queryIdx].pt for m in buenos])
    p2 = np.float64([k2[m.trainIdx].pt for m in buenos])
    E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, mask = cv2.recoverPose(E, p1, p2, K, mask=mask)
    ok = mask.ravel() > 0
    if ok.sum() < 60:
        return None
    p1, p2 = p1[ok], p2[ok]
    Kinv = np.linalg.inv(K)
    r1 = (Kinv @ np.column_stack([p1, np.ones(len(p1))]).T).T
    r2 = (Kinv @ np.column_stack([p2, np.ones(len(p2))]).T).T
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
    # Paralaje de la traslación: el ángulo entre el rayo 2 y el rayo 1 girado con R.
    r1g = (R @ r1.T).T
    par = np.degrees(np.arccos(np.clip(np.sum(r1g * r2, axis=1), -1, 1)))
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P0, P1, p1.T, p2.T)
    X = X[:3] / X[3]
    Z = X[2]
    Z2 = (R @ X + t)[2]
    bien = (Z > 0) & (Z2 > 0) & (par > 0.3)
    if bien.sum() < 40:
        return None
    return p1[bien], 1.0 / Z[bien], float(np.median(par)), par[bien]


def ajustar(x: np.ndarray, y: np.ndarray, iters: int = 4):
    """y = a·x + c robusto (recorte iterativo a 3·MAD). (a, c, error estándar de c, n)."""
    ok = np.isfinite(x) & np.isfinite(y)
    for _ in range(iters):
        if ok.sum() < 10:
            return math.nan, math.nan, math.nan, int(ok.sum())
        A = np.column_stack([x[ok], np.ones(ok.sum())])
        coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        res = y - (coef[0] * x + coef[1])
        mad = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok]))) + 1e-9
        nuevo = np.isfinite(x) & np.isfinite(y) & (np.abs(res) < 3 * mad)
        if (nuevo == ok).all():
            break
        ok = nuevo
    A = np.column_stack([x[ok], np.ones(ok.sum())])
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    res = y[ok] - A @ coef
    s2 = float(res @ res) / max(ok.sum() - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(coef[0]), float(coef[1]), float(math.sqrt(cov[1, 1])), int(ok.sum())


def muestrear(arr: np.ndarray, valid: np.ndarray, uv: np.ndarray, half: int = 2) -> np.ndarray:
    out = np.full(len(uv), np.nan)
    h, w = arr.shape
    for i, (u, v) in enumerate(uv):
        c, r = int(round(u)), int(round(v))
        if not (half <= c < w - half and half <= r < h - half):
            continue
        win = arr[r - half : r + half + 1, c - half : c + half + 1]
        ok = valid[r - half : r + half + 1, c - half : c + half + 1]
        if ok.mean() > 0.6:
            out[i] = float(np.median(win[ok]))
    return out


def a_tablero(uv: np.ndarray, desde, hacia) -> np.ndarray:
    """Píxeles de la izquierda rectificada con `desde` -> rectificada con `hacia` (vía la cruda)."""
    P = desde.rect.P1
    rays = np.column_stack(
        [(uv[:, 0] - P[0, 2]) / P[0, 0], (uv[:, 1] - P[1, 2]) / P[1, 1], np.ones(len(uv))]
    )
    rays = rays @ desde.rect.R1
    raw = project(desde.model, rays, np.zeros(3), np.zeros(3), desde.left)
    return undistort_points(hacia.model, raw, hacia.left, hacia.rect.R1, hacia.rect.P1)


def resumir(filas: list[dict], max_se: float, min_rango: float) -> dict:
    """Por clip: c combinado de los tramos que pasan el filtro interno, contra el tablero."""
    out = {"filtro": {"se_mov_max_px": max_se, "rango_invz_min": min_rango}, "clips": {}}
    difs_tramo, difs_clip = [], []
    for clip in sorted({f["clip"] for f in filas}):
        fs = [f for f in filas if f["clip"] == clip]
        buenos = [f for f in fs if np.isfinite(f["se_mov"]) and f["se_mov"] <= max_se
                  and (f["rango_invz"] or 0) >= min_rango]  # fmt: skip
        c_tab = float(np.median([f["c_tab"] for f in fs]))
        fila = {"tramos": len(fs), "pasan": len(buenos), "c_tab_mediana": round(c_tab, 3)}
        if buenos:
            c = np.array([f["c_mov"] for f in buenos])
            w = 1 / np.array([f["se_mov"] for f in buenos]) ** 2
            fila["c_mov_mediana"] = round(float(np.median(c)), 3)
            fila["c_mov_ponderado"] = round(float(np.sum(w * c) / np.sum(w)), 3)
            fila["dif_mediana"] = round(float(np.median(c)) - c_tab, 3)
            difs_clip.append(float(np.median(c)) - c_tab)
            difs_tramo += [f["c_mov"] - f["c_tab"] for f in buenos]
        out["clips"][clip] = fila
    if difs_tramo:
        out["tramos_que_pasan"] = len(difs_tramo)
        out["abs_dif_tramo_mediana_px"] = round(float(np.median(np.abs(difs_tramo))), 3)
        out["abs_dif_clip_mediana_px"] = round(float(np.median(np.abs(difs_clip))), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--camara", default="camara-desconocida-2")
    ap.add_argument("--por-clip", type=int, default=10)
    ap.add_argument("--saltos", default="5,10,20", help="en cuadros")
    ap.add_argument("--min-paralaje", type=float, default=1.0, help="grados, mediana")
    ap.add_argument("--max-paralaje", type=float, default=6.0, help="grados, mediana")
    ap.add_argument("--movimiento-con", choices=["perfil", "tablero"], default="perfil")
    ap.add_argument("--max-se", type=float, default=1.0, help="px a 1920, error estándar de c")
    ap.add_argument("--min-rango", type=float, default=1.8, help="P90/P10 de 1/Z del movimiento")
    ap.add_argument("--salida", default=str(ROOT / "outputs" / "corrimiento"))
    args = ap.parse_args()

    cfg = load_config(None)
    tablero = StereoCalibration.load(ROOT / cfg["camera"]["calibration"])
    perfil = {p.id: p for p in cargar_perfiles()}[args.camara]
    cal_p = calibracion_de(perfil)
    assert tuple(cal_p.image_size) == tuple(tablero.image_size)
    geo_p, geo_t = cal_p.geometry(), tablero.geometry()

    from visionx.depth.bench import _estimators
    from visionx.depth.crestereo_adapt.align_apply import Alineador

    ns = argparse.Namespace(incertidumbre=None)
    est_p = _estimators(["crestereo-preciso"], cfg, geo_p, ns)["crestereo-preciso"]
    est_t = _estimators(["crestereo-preciso"], cfg, geo_t, ns)["crestereo-preciso"]

    sift = cv2.SIFT_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    q = 0.5
    Kp = cal_p.rect.P1[:, :3].copy()
    Kt = tablero.rect.P1[:, :3].copy()
    Kq = Kp.copy()
    Kq[:2] *= q
    saltos = [int(s) for s in args.saltos.split(",")]
    out_dir = Path(args.salida) / (time.strftime("%Y%m%d-%H%M%S") + f"-mov-{args.movimiento_con}")
    out_dir.mkdir(parents=True, exist_ok=True)
    filas = []
    for clip in args.clips:
        folder = ROOT / "recordings" / clip
        t0 = time.time()
        # Paso 1: rasgos del ojo izquierdo (perfil) en todos los cuadros, en una ventana móvil
        # (memoria acotada); se prueban los saltos contra los cuadros anteriores.
        ventana = deque(maxlen=max(saltos) + 1)
        cand = []
        n_cuadros = 0
        for i, f in leer(folder, cal_p, None, 1):
            n_cuadros += 1
            kd = rasgos(f.left, q, sift)
            ventana.append((i, f.frame_id, kd))
            for s in saltos:
                if len(ventana) > s:
                    i1, fid1, (k1, d1) = ventana[-1 - s]
                    m = movimiento(k1, d1, kd[0], kd[1], Kq, bf)
                    if m is not None and args.min_paralaje <= m[2] <= args.max_paralaje:
                        cand.append((len(m[0]), m[2], fid1, f.frame_id, i1))
        # Los de más puntos, con cuadros t separados (≥ 15 cuadros).
        cand.sort(reverse=True)
        elegidos, usados = [], []
        for _npts, par, fid1, fid2, i in cand:
            if all(abs(i - j) >= 15 for j in usados):
                elegidos.append((fid1, fid2, par))
                usados.append(i)
            if len(elegidos) >= args.por_clip:
                break
        print(f"{clip}: {n_cuadros} cuadros, {len(cand)} pares con paralaje, "
              f"{len(elegidos)} elegidos ({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
        if not elegidos:
            continue
        ids = {e[0] for e in elegidos} | {e[1] for e in elegidos}
        fp = {f.frame_id: f for _, f in leer(folder, cal_p, ids)}
        ft = {f.frame_id: f for _, f in leer(folder, tablero, ids)}
        # Alineación del derecho con el clásico, sobre los cuadros elegidos (como la app).
        t_ids = sorted(e[0] for e in elegidos)
        rights, info = Alineador("clasico", geo_p, np.zeros(5)).corregir(
            [(fp[i].left, fp[i].right) for i in t_ids]
        )
        for i, r in zip(t_ids, rights, strict=True):
            fp[i] = dataclasses.replace(fp[i], right=r)
        for fid1, fid2, _par in elegidos:
            # El movimiento se mide en la izquierda del perfil (lo real: cámara desconocida) o,
            # como techo del método, en la del tablero (cámara conocida exacta).
            fm, Km = (ft, Kt) if args.movimiento_con == "tablero" else (fp, Kp)
            k1, d1 = sift.detectAndCompute(cv2.cvtColor(fm[fid1].left, cv2.COLOR_BGR2GRAY), None)
            k2, d2 = sift.detectAndCompute(cv2.cvtColor(fm[fid2].left, cv2.COLOR_BGR2GRAY), None)
            m = movimiento(k1, d1, k2, d2, Km, bf)
            if m is None:
                continue
            uv_m, inv_z_mov, par_med, par_pts = m
            if args.movimiento_con == "tablero":
                uv, uv_t = a_tablero(uv_m, tablero, cal_p), uv_m
            else:
                uv, uv_t = uv_m, a_tablero(uv_m, cal_p, tablero)
            rp = est_p.predict(fp[fid1])
            rt = est_t.predict(ft[fid1])
            sx = rp.size[0] / geo_p.size[0]
            d_u = muestrear(rp.disparity_px, rp.valid_mask, uv * sx) + rp.doffs
            d_u *= ANCHO_REF / rp.size[0]  # px a 1920
            st = rt.size[0] / geo_t.size[0]
            z_t = muestrear(rt.depth_m, rt.valid_mask, uv_t * st)
            ok = np.isfinite(d_u) & np.isfinite(z_t) & (z_t > 0.2) & (z_t < 15)
            a_m, c_m, se_m, n_m = ajustar(inv_z_mov[ok], d_u[ok])
            a_t, c_t, se_t, n_t = ajustar(1 / z_t[ok], d_u[ok])
            # La escala del movimiento contra el tablero: si la profundidad del movimiento
            # está bien, 1/Z_mov ∝ 1/Z_tablero (correlación cerca de 1).
            corr = (
                float(np.corrcoef(inv_z_mov[ok], 1 / z_t[ok])[0, 1]) if ok.sum() > 5 else math.nan
            )
            z_ok = z_t[ok]
            inv = inv_z_mov[ok]
            # Señal interna (sin tablero) para quedarse con los tramos buenos: rango de 1/Z.
            rango = float(np.percentile(inv, 90) / np.percentile(inv, 10)) if ok.sum() > 5 else None
            fila = {
                "clip": clip, "t": fid1, "t2": fid2, "paralaje_deg": round(par_med, 2),
                "n": int(ok.sum()),
                "z_min": round(float(z_ok.min()), 2) if ok.any() else None,
                "z_max": round(float(z_ok.max()), 2) if ok.any() else None,
                "c_mov": round(c_m, 3), "se_mov": round(se_m, 3), "n_mov": n_m,
                "c_tab": round(c_t, 3), "se_tab": round(se_t, 3), "n_tab": n_t,
                "dif": round(c_m - c_t, 3), "corr_invz": round(corr, 4),
                "a_tab": round(a_t, 2),
                "rango_invz": round(rango, 2) if rango is not None else None,
            }  # fmt: skip
            filas.append(fila)
            print(json.dumps(fila), flush=True)
            np.savez_compressed(
                out_dir / f"{clip}-{fid1}.npz", uv=uv, inv_z_mov=inv_z_mov, d_u=d_u, z_t=z_t
            )
        print(f"  alineación: {info.aplica}", flush=True)
    (out_dir / "tramos.json").write_text(json.dumps(filas, indent=1))
    resumen = resumir(filas, args.max_se, args.min_rango)
    (out_dir / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    print(json.dumps(resumen, indent=1, ensure_ascii=False))
    print(f"salida: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
