"""
Cash Secured Put Screener
============================
Objetivo: vender puts OTM/ATM con prima >= umbral mínimo, expresado como
% del STRIKE (retorno sobre el capital realmente comprometido, no sobre
el precio actual).

NOVEDAD — MÚLTIPLES STRIKES POR TICKER:
Antes se devolvía UN solo strike por ticker (el más alejado que cumplía
la prima mínima). Ahora, con el checkbox "Mostrar todos los strikes que
cumplen", se devuelven TODOS los strikes OTM/ATM que pasan los filtros
(prima >= mínimo, o dentro de la banda mín–máx), uno por fila, con un
tope opcional de strikes por ticker (se conservan los más seguros). Sin
el checkbox, el comportamiento es el de antes (solo el más seguro).
- El filtro de dividendos se evalúa POR STRIKE (depende del colchón OTM
  de cada uno).
- El embudo de diagnóstico sigue contando TICKERS, no filas.
- La pestaña Detalle permite elegir ticker y strike.
- El gráfico de precio dibuja una línea horizontal por cada strike del
  mismo ticker (coloreada según la prima %), el precio actual y una banda
  con el rango de strikes.

NOVEDAD — SKEW25 (INFORMATIVO):
Se calcula por ticker, a partir de la cadena del vencimiento objetivo (sin
llamadas extra a la red): Skew25 = IV del put de delta -0.25 menos IV del
call de delta +0.25, en puntos de volatilidad. Un skew alto significa que
el mercado paga mucho más por protección bajista que por exposición
alcista (el paper SSRN 7626643 lo asocia con peores retornos a 5 días).
Aparece como columna en la tabla, en el detalle y en el CSV. En el
post-filter hay un filtro OPCIONAL (OFF por defecto) que excluye los
tickers del X% de skew más alto del escaneo.

CALCULADORAS DE RECOVERY (covered calls ATM / ITM):
- Recovery Asignación: tras una asignación de CSP (precio de asignación,
  prima cobrada y comisión).
- Recovery Posición: pérdida latente TOTAL en $ (sin comisión). Checkbox
  "Shares":
    · Marcado (tienes las acciones): covered calls ATM/ITM. Coste base
      efectivo = precio en vivo + pérdida/100.
    · Desmarcado (sin acciones): cash secured puts ATM/OTM cuya PRIMA
      recupera la pérdida (neto = prima x 100 - pérdida), núcleo
      _recovery_search_put. En la tabla "ITM" pasa a "OTM" y se añade la
      columna Capital requerido (strike x 100).
Ambas comparten el bloque de resultados (render_recovery_options); las
calls usan _recovery_search y los puts _recovery_search_put.

RESULTADOS DE RECOVERY — TABLA UNIFICADA:
Los resultados se muestran en UNA sola tabla comparativa (mismas columnas
para todas las filas) con estas selecciones:
  1) 🥇 ATM: vencimiento más cercano que cubre la pérdida.
  2) 🥈 ATM: siguiente vencimiento (para comparar).
  3) 📅 ITM más cercano: vencimiento más cercano (dentro de max_dte) con
     algún ITM con resultado neto >= margen; en él, el strike más profundo.
  4) 🏆 ITM más profundo: el strike más bajo (mayor % ITM) de todos los
     vencimientos dentro de max_dte con resultado neto >= margen.
Las selecciones ITM exigen un MARGEN MÍNIMO (RECOVERY_MIN_MARGIN = $20,
para cubrir comisiones y slippage). Se eliminaron las tarjetas ITM de
referencia (mejor DTE / mayor delta) por redundantes.

El % se calcula sobre el strike (= capital que reservas, strike x 100)
porque es el capital que de verdad arriesgas en un cash secured put.

FILTROS (activables/desactivables desde la UI salvo los marcados [fijo]):
- Precio del subyacente: rango configurable
- Precio > SMA30 [toggle, OFF por defecto]
- Precio > SMA200 [toggle]
- Sin earnings entre la fecha de ENTRADA y el vencimiento [toggle, ON]
- Sin riesgo de hueco por dividendo [toggle, ON] — ver docstring de
  has_dividend_gap_risk()
- OI mínimo del strike [toggle]
- Spread bid-ask <= X% de la prima [toggle, OFF por defecto]
- Prima mínima objetivo (% del STRIKE), o banda mín-máx opcional
  [toggle; modo diagnóstico ignora ambos]
- Bid > 0 y Ask > 0 (opción realmente cotizada) [fijo]
- Ticker con opciones semanales listadas [fijo]
- Vencimiento = EXACTAMENTE la fecha objetivo, sin tolerancia [fijo]
- Filtros adicionales POST-escaneo (sobre resultados ya obtenidos, sin
  red): distancia OTM mínima, |delta| máximo, OI mínimo, volumen mínimo
  y, opcionalmente, exclusión del X% de skew25 más alto.
(El filtro PCR < 1.0 se eliminó: el PCR sigue como columna informativa.)

RANKING: por OTM_% descendente por defecto (configurable en resultados).
PRECIO DE OPCIÓN: midprice (bid+ask)/2 siempre.
PRECIO DEL SUBYACENTE: en vivo vía Alpaca (latest trade), con fallback al
último cierre histórico (yfinance) si Alpaca no devuelve dato.
CAPITAL REQUERIDO: strike x 100.
DATOS: opciones vía Alpaca — utils/utils_alpaca.py. Precio diario/SMA30/
SMA200/RV10 vía yfinance.

UNIVERSO — CBOE "AVAILABLE WEEKLYS":
Además del universo fijo (210 tickers) + Russell 1000 dinámico,
get_full_universe() descarga el CSV público de Cboe con los tickers que
tienen opciones semanales listadas y añade (Type='CboeWeeklys') los de
las secciones ETFs/ETNs y Equity que no estuvieran ya. Las secciones de
índices se ignoran a propósito. Si la descarga falla, se degrada de forma
silenciosa (nunca es un error fatal). El filtro fijo has_weekly_options()
de Alpaca en Fase 2 sigue siendo la verificación real.
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import csv
from datetime import datetime, timedelta, date
from statistics import NormalDist
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import warnings
import socket
import logging
import plotly.graph_objects as go
import plotly.express as px

from utils.utils import check_password
from utils.tickers import create_tickers_universe
from utils.utils_alpaca import (
    get_option_expirations,
    has_weekly_options,
    get_option_chain,
    get_live_price,
)

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("csp_screener")

SOCKET_TIMEOUT = 15
socket.setdefaulttimeout(SOCKET_TIMEOUT)

MAX_WORKERS = 3
SPREAD_MAX_PCT_OF_PREMIUM = 50.0

_N = NormalDist()
RISK_FREE_RATE = 0.045

# Skew25: delta objetivo y tolerancia máxima para aceptar el strike más
# cercano (la cadena semanal es poco densa, no siempre hay un 25δ exacto)
SKEW_TARGET_DELTA = 0.25
SKEW_DELTA_TOLERANCE = 0.08
# Mínimo de tickers distintos para que el percentil de skew tenga sentido
SKEW_MIN_TICKERS = 20

# CSV público de Cboe "Available Weeklys"
CBOE_WEEKLYS_CSV_URL = "https://www.cboe.com/available_weeklys/get_csv_download/"

CBOE_SECTION_MARKERS = {
    "available weeklys - exchange traded products (etfs and etns)": "etf",
    "available weeklys - equity": "equity",
}

CBOE_REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0.0.0 Safari/537.36"
}

REASON_ORDER = [
    "ok", "no_daily_data", "price_out_of_range", "sma_unavailable",
    "below_sma30", "below_sma200", "earnings_in_period",
    "no_expirations", "no_weekly_options",
    "no_expiration_exact_dte", "no_puts_chain",
    "no_put_candidate", "dividend_risk", "error",
]

REASON_LABELS = {
    "ok": "✅ Pasó todos los filtros",
    "no_daily_data": "Sin datos diarios (Fase 1)",
    "price_out_of_range": "Precio fuera de rango (Fase 1)",
    "sma_unavailable": "No hay suficiente histórico para SMA30/SMA200 (Fase 1)",
    "below_sma30": "Precio <= SMA30 (Fase 1)",
    "below_sma200": "Precio <= SMA200 (Fase 1)",
    "earnings_in_period": "Earnings entre la fecha de entrada y el vencimiento (Fase 2)",
    "no_expirations": "Sin vencimientos de opciones listados en Alpaca (Fase 2)",
    "no_weekly_options": "Sin cadencia de opciones semanales (Fase 2) [fijo]",
    "no_expiration_exact_dte": "Sin vencimiento EXACTO en la fecha objetivo (Fase 2) [fijo]",
    "no_puts_chain": "Cadena de puts vacía/no disponible en Alpaca (Fase 2)",
    "no_put_candidate": "Sin strike OTM que cumpla prima/OI/bid/ask/spread (Fase 2)",
    "dividend_risk": "Riesgo de hueco por dividendo antes del vencimiento (Fase 2)",
    "error": "Excepción no controlada",
}

_debug_lock = Lock()
_debug_samples = {}
_price_samples = []
_MAX_DEBUG_SAMPLES = 5

def _record_debug(reason, msg):
    with _debug_lock:
        bucket = _debug_samples.setdefault(reason, [])
        if len(bucket) < _MAX_DEBUG_SAMPLES:
            bucket.append(str(msg)[:200])

def _record_price(ticker, price):
    with _debug_lock:
        if len(_price_samples) < 5000:
            _price_samples.append((ticker, price))

def _reset_debug():
    with _debug_lock:
        _debug_samples.clear()
        _price_samples.clear()

def _clean_ticker(raw):
    if raw is None:
        return None
    t = str(raw).strip().replace("&amp;", "&").upper()
    if not t or t in ("-", "NAN", "N/A", ""):
        return None
    return t.replace(" ", "")

def _safe_int(x, default=0):
    """int() tolerante a None/NaN (el volumen/OI de Alpaca a veces vienen
    vacíos)."""
    try:
        v = pd.to_numeric(x, errors="coerce")
        if v is None or pd.isna(v):
            return default
        return int(v)
    except Exception:
        return default

# ======================================================================
# 0. UNIVERSO
# ======================================================================

@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_cboe_weeklys_tickers():
    """Descarga el CSV público de 'Available Weeklys' de Cboe y extrae
    los tickers de las secciones de ETFs/ETNs y Acciones individuales
    (las secciones de índices se ignoran a propósito).

    Cada sección empieza con una línea marcador de texto libre, seguida de
    filas "TICKER","NOMBRE" hasta la siguiente sección. Cacheado 24h.

    Devuelve un set de tickers (vacío si la descarga o el parseo fallan —
    nunca es un error fatal)."""
    try:
        resp = requests.get(CBOE_WEEKLYS_CSV_URL, headers=CBOE_REQUEST_HEADERS, timeout=20)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig", errors="replace")
    except Exception as e:
        logger.warning(f"[cboe_weeklys] descarga falló: {e}")
        return set()

    tickers = set()
    current_section = None
    try:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            low = line.lower()
            matched = None
            for marker, name in CBOE_SECTION_MARKERS.items():
                if low.startswith(marker):
                    matched = name
                    break
            if matched:
                current_section = matched
                continue

            if current_section not in ("etf", "equity"):
                continue

            try:
                row = next(csv.reader([line]))
            except Exception:
                continue
            if not row:
                continue

            ticker = _clean_ticker(row[0])
            if ticker:
                tickers.add(ticker)
    except Exception as e:
        logger.warning(f"[cboe_weeklys] parseo falló: {e}")
        return set()

    if len(tickers) < 50:
        logger.warning(f"[cboe_weeklys] solo {len(tickers)} tickers extraídos — probablemente mal parseado, se descarta")
        return set()

    return tickers

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_full_universe():
    """Universo completo: base fija (210) + Russell 1000 dinámico AMPLIADO
    con los tickers de Cboe Weeklys que no estuvieran ya presentes. La
    ampliación de Cboe es aditiva y best-effort."""
    df = create_tickers_universe(include_russell1000=True)
    if df is None or df.empty:
        df = pd.DataFrame(columns=["Ticker", "Type"])
    else:
        df = df.copy()

    df["Ticker"] = df["Ticker"].apply(_clean_ticker)
    df = df.dropna(subset=["Ticker"]).drop_duplicates("Ticker").reset_index(drop=True)

    existing = set(df["Ticker"])
    cboe_tickers = get_cboe_weeklys_tickers()
    cboe_new = sorted(t for t in cboe_tickers if t and t not in existing)

    if cboe_new:
        cboe_df = pd.DataFrame({"Ticker": cboe_new, "Type": "CboeWeeklys"})
        df = pd.concat([df, cboe_df], ignore_index=True)
        df = df.drop_duplicates("Ticker").reset_index(drop=True)

    n_r = int((df["Type"] == "Russell1000").sum()) if "Type" in df.columns else 0
    n_cboe_new = len(cboe_new)
    meta = {
        "r1000_ok": n_r > 0,
        "r1000_count": n_r,
        "cboe_ok": len(cboe_tickers) > 0,
        "cboe_total_found": len(cboe_tickers),
        "cboe_new_count": n_cboe_new,
        "extra_count": len(df) - n_r - n_cboe_new,
        "total_count": len(df),
    }
    return df[["Ticker"]].sort_values("Ticker").reset_index(drop=True), meta

def refresh_universe():
    get_full_universe.clear()
    return get_full_universe()

# ======================================================================
# 1. DATOS DIARIOS + SMA30/SMA200 (Fase 1 — paralela)
# ======================================================================

@st.cache_data(ttl=1800, show_spinner=False)
def get_daily_data(ticker):
    """Descarga precio diario AJUSTADO vía yf.Ticker().history() (yf.download()
    devuelve columnas mal aplanadas en esta instalación). Ventana de 420
    días calendario para tener margen sobre el mínimo de 205 filas que
    exige SMA200."""
    try:
        end = datetime.now() + timedelta(days=1)
        start = end - timedelta(days=420)
        data = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=True)
        if data is None or data.empty or len(data) < 205:
            _record_debug("no_daily_data", f"{ticker}: descarga vacía o insuficiente ({0 if data is None else len(data)} filas)")
            return None
        data = data.dropna(subset=["Close"])
        if data.empty or len(data) < 205:
            _record_debug("no_daily_data", f"{ticker}: tras limpiar NaN quedan {len(data)} filas")
            return None
        data.index = pd.to_datetime(data.index)
        return data
    except Exception as e:
        _record_debug("no_daily_data", f"{ticker}: {e}")
        return None

def get_trend_info(close):
    """SMA30 y SMA200 y distancia del precio a cada una. None si no hay
    histórico suficiente para SMA200."""
    try:
        if len(close) < 205:
            return None
        sma30 = close.rolling(30).mean()
        sma200 = close.rolling(200).mean()
        price = float(close.iloc[-1])
        sma30_now = float(sma30.iloc[-1])
        sma200_now = float(sma200.iloc[-1])
        return {
            "sma30": round(sma30_now, 2),
            "dist_sma30_pct": round((price - sma30_now) / sma30_now * 100, 2),
            "above_sma30": price > sma30_now,
            "sma200": round(sma200_now, 2),
            "dist_sma200_pct": round((price - sma200_now) / sma200_now * 100, 2),
            "above_sma200": price > sma200_now,
        }
    except Exception:
        return None

def get_rv10(close):
    try:
        if len(close) < 12:
            return None
        rets = np.log(close / close.shift(1)).dropna()
        return round(float(rets.iloc[-10:].std() * np.sqrt(252) * 100), 2)
    except Exception:
        return None

# ======================================================================
# 2. BLACK-SCHOLES DELTA (put / call)
# ======================================================================

def bs_put_delta(S, K, T_years, sigma, r=RISK_FREE_RATE):
    """Delta de un put europeo (Black-Scholes): N(d1) - 1, entre -1 y 0.
    |delta| aproxima la probabilidad de acabar ITM (asignación)."""
    try:
        if T_years <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return None
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_years) / (sigma * np.sqrt(T_years))
        return round(float(_N.cdf(d1) - 1), 3)
    except Exception:
        return None

def bs_call_delta(S, K, T_years, sigma, r=RISK_FREE_RATE):
    """Delta de un call europeo (Black-Scholes): N(d1), entre 0 y 1."""
    try:
        if T_years <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return None
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_years) / (sigma * np.sqrt(T_years))
        return round(float(_N.cdf(d1)), 3)
    except Exception:
        return None

# ======================================================================
# 2b. EARNINGS Y RIESGO DE HUECO POR DIVIDENDO
# ======================================================================

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_earnings_and_dividend_info(ticker):
    """Fecha de earnings y datos de dividendo (ex-date + último importe
    pagado, como estimación del próximo). Cacheado 6h."""
    info = {"earnings_date": None, "ex_div_date": None, "div_amount": None}
    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar
        if cal:
            ed = cal.get("Earnings Date")
            if isinstance(ed, list):
                ed = ed[0] if ed else None
            if ed is not None:
                try:
                    info["earnings_date"] = pd.to_datetime(ed).date()
                except Exception:
                    pass
            exd = cal.get("Ex-Dividend Date")
            if isinstance(exd, list):
                exd = exd[0] if exd else None
            if exd is not None:
                try:
                    info["ex_div_date"] = pd.to_datetime(exd).date()
                except Exception:
                    pass
        divs = stock.dividends
        if divs is not None and not divs.empty:
            info["div_amount"] = float(divs.iloc[-1])
    except Exception as e:
        _record_debug("error", f"{ticker}: calendario/dividendos: {e}")
    return info

def has_earnings_in_period(earnings_date, entry_date, target_date):
    """True si hay earnings conocidos entre la fecha de ENTRADA y el
    vencimiento, ambas inclusive."""
    if earnings_date is None:
        return False
    return entry_date <= earnings_date <= target_date

def has_dividend_gap_risk(ex_div_date, div_amount, entry_date, exp_date_obj, otm_distance_dollar):
    """Riesgo de hueco por dividendo — ADAPTADO para puts. En el ex-date
    el precio cae mecánicamente por el importe del dividendo; si ese
    importe por sí solo es mayor o igual que tu colchón OTM (precio actual
    - strike), la caída del propio dividendo podría meter el put en el
    dinero sin que se mueva nada más. Se evalúa POR STRIKE."""
    if ex_div_date is None or div_amount is None or div_amount <= 0:
        return False
    if entry_date <= ex_div_date <= exp_date_obj:
        return div_amount >= otm_distance_dollar
    return False

# ======================================================================
# 3. PUT/CALL RATIO (informativo) Y SKEW25 (sobre una cadena ya
#    descargada, sin red)
# ======================================================================

def compute_pcr(calls, puts, current_price, range_pct=15):
    """PCR de open interest en ±range_pct% del precio. Ya NO es un filtro:
    solo se muestra como columna informativa."""
    try:
        lo = current_price * (1 - range_pct / 100)
        hi = current_price * (1 + range_pct / 100)
        c_filt = calls[(calls["strike"] >= lo) & (calls["strike"] <= hi)]
        p_filt = puts[(puts["strike"] >= lo) & (puts["strike"] <= hi)]
        c_oi = float(c_filt["openInterest"].fillna(0).sum())
        p_oi = float(p_filt["openInterest"].fillna(0).sum())
        if c_oi == 0:
            return None
        return round(p_oi / c_oi, 3)
    except Exception:
        return None

def _iv_at_target_delta(chain_df, current_price, T_years, target_delta, is_put):
    """IV de la opción cuya delta Black-Scholes está más cerca de
    target_delta (en valor absoluto), solo si la distancia es <=
    SKEW_DELTA_TOLERANCE. Usa únicamente opciones realmente cotizadas
    (bid>0, ask>0) con IV válida. Devuelve None si no hay ninguna."""
    try:
        c = chain_df.copy()
        c["bid"] = pd.to_numeric(c["bid"], errors="coerce").fillna(0)
        c["ask"] = pd.to_numeric(c["ask"], errors="coerce").fillna(0)
        c["iv"] = pd.to_numeric(c["impliedVolatility"], errors="coerce")
        c = c[(c["bid"] > 0) & (c["ask"] > 0) & (c["iv"] > 0)]
        if c.empty:
            return None

        fn = bs_put_delta if is_put else bs_call_delta
        c["delta_bs"] = [
            fn(current_price, float(k), T_years, float(iv))
            for k, iv in zip(c["strike"], c["iv"])
        ]
        c = c.dropna(subset=["delta_bs"])
        if c.empty:
            return None

        c["dist"] = (c["delta_bs"].abs() - target_delta).abs()
        best = c.sort_values("dist", ascending=True).iloc[0]
        if float(best["dist"]) > SKEW_DELTA_TOLERANCE:
            return None
        return float(best["iv"])
    except Exception:
        return None

def compute_skew25(calls, puts, current_price, dte_calendar):
    """Skew25 = IV del put de delta -0.25 menos IV del call de delta +0.25,
    en PUNTOS de volatilidad (p. ej. 4.5 = 4.5 puntos). Skew alto = el
    mercado paga más por protección bajista que por exposición alcista.
    Devuelve None si falta cualquiera de las dos patas (el dato ausente NO
    es una señal de riesgo y no se usa para excluir)."""
    try:
        if calls is None or calls.empty or puts is None or puts.empty:
            return None
        T_years = dte_calendar / 365.0
        if T_years <= 0:
            return None
        iv_put = _iv_at_target_delta(puts, current_price, T_years, SKEW_TARGET_DELTA, is_put=True)
        iv_call = _iv_at_target_delta(calls, current_price, T_years, SKEW_TARGET_DELTA, is_put=False)
        if iv_put is None or iv_call is None:
            return None
        return round((iv_put - iv_call) * 100, 2)
    except Exception:
        return None

# ======================================================================
# 4. CANDIDATOS: TODOS los puts OTM/ATM que cumplen la prima mínima
# ======================================================================

def find_put_candidates(puts_df, current_price, dte_calendar,
                        premium_min_pct, premium_max_pct,
                        apply_oi_filter, min_oi,
                        apply_spread_filter, spread_max_pct,
                        diagnostic_mode=False):
    """Entre los puts OTM/ATM (strike <= precio, intrínseco=0 y prima =
    extrínseco entero), filtra por prima mínima (% del STRIKE) y devuelve
    la LISTA COMPLETA de strikes que cumplen, ordenada del más seguro
    (mayor OTM_%) al más cercano al dinero. El llamador decide si se queda
    solo con el primero o con varios (y aplica el filtro de dividendos por
    strike). Devuelve [] si no hay ninguno."""
    try:
        otm = puts_df[puts_df["strike"] <= current_price].copy()
        if otm.empty:
            return []

        otm["bid"] = pd.to_numeric(otm["bid"], errors="coerce").fillna(0)
        otm["ask"] = pd.to_numeric(otm["ask"], errors="coerce").fillna(0)
        otm["mid"] = (otm["bid"] + otm["ask"]) / 2
        otm = otm[(otm["bid"] > 0) & (otm["ask"] > 0) & (otm["mid"] > 0)]
        if otm.empty:
            return []

        otm["oi"] = pd.to_numeric(
            otm.get("openInterest", pd.Series(0, index=otm.index)), errors="coerce"
        ).fillna(0)
        if apply_oi_filter:
            otm = otm[otm["oi"] >= min_oi]
            if otm.empty:
                return []

        # premium_pct = retorno sobre el capital comprometido (strike x 100)
        otm["premium_pct"] = otm["mid"] / otm["strike"] * 100
        otm["otm_pct"] = (current_price - otm["strike"]) / current_price * 100
        otm["spread_dollar"] = otm["ask"] - otm["bid"]
        otm["spread_pct"] = otm["spread_dollar"] / otm["mid"] * 100

        if apply_spread_filter:
            otm = otm[otm["spread_dollar"] <= otm["mid"] * (spread_max_pct / 100)]
            if otm.empty:
                return []

        if diagnostic_mode:
            candidates = otm
        elif premium_max_pct is not None:
            candidates = otm[
                (otm["premium_pct"] >= premium_min_pct) & (otm["premium_pct"] <= premium_max_pct)
            ]
        else:
            candidates = otm[otm["premium_pct"] >= premium_min_pct]
        if candidates.empty:
            return []

        # Más seguro primero (mayor OTM_%)
        candidates = candidates.sort_values("otm_pct", ascending=False)

        T_years = dte_calendar / 365.0
        out = []
        for _, row in candidates.iterrows():
            iv_raw = row.get("impliedVolatility")
            try:
                iv = float(iv_raw) if iv_raw is not None else 0.0
            except Exception:
                iv = 0.0
            if np.isnan(iv):
                iv = 0.0

            strike = float(row["strike"])
            delta = bs_put_delta(current_price, strike, T_years, iv) if iv > 0 else None

            prem_pct = float(row["premium_pct"])
            meets_range = prem_pct >= premium_min_pct
            if premium_max_pct is not None:
                meets_range = meets_range and prem_pct <= premium_max_pct

            out.append({
                "strike": strike,
                "mid": round(float(row["mid"]), 2),
                "bid": round(float(row["bid"]), 2),
                "ask": round(float(row["ask"]), 2),
                "premium_pct": round(prem_pct, 3),
                "otm_pct": round(float(row["otm_pct"]), 2),
                "spread_pct": round(float(row["spread_pct"]), 2),
                "oi": _safe_int(row.get("oi", 0)),
                "volume": _safe_int(row.get("volume", 0)),
                "iv_pct": round(iv * 100, 2) if iv > 0 else None,
                "delta": delta,
                "in_target_band": bool(meets_range),
            })
        return out
    except Exception as e:
        _record_debug("error", f"find_put_candidates: {e}")
        return []

# ======================================================================
# 4c. CALCULADORAS RECOVERY: covered call ATM / ITM
#     - Recovery Asignación (tras una asignación de CSP)
#     - Recovery Posición (acciones ya en cartera con pérdida latente)
#     Ambas comparten el núcleo _recovery_search() y el bloque de
#     resultados render_recovery_options() (tabla unificada).
# ======================================================================

RECOVERY_MAX_DTE = 60

# Resultado neto mínimo ($ por contrato) que exigen las selecciones
# "ITM más cercano" e "ITM más profundo", para cubrir comisiones y slippage.
RECOVERY_MIN_MARGIN = 20.0

def find_atm_call_candidate(calls_df, current_price):
    """De la cadena de calls de un vencimiento, elige el strike MÁS
    CERCANO al precio actual (ATM real) — el que concentra el mayor
    valor extrínseco."""
    try:
        c = calls_df.copy()
        c["bid"] = pd.to_numeric(c["bid"], errors="coerce").fillna(0)
        c["ask"] = pd.to_numeric(c["ask"], errors="coerce").fillna(0)
        c["mid"] = (c["bid"] + c["ask"]) / 2
        c = c[(c["bid"] > 0) & (c["ask"] > 0) & (c["mid"] > 0)]
        if c.empty:
            return None

        c["dist"] = (c["strike"] - current_price).abs()
        best = c.sort_values("dist", ascending=True).iloc[0]

        iv = float(best.get("impliedVolatility") or 0)
        return {
            "strike": float(best["strike"]),
            "mid": round(float(best["mid"]), 2),
            "bid": round(float(best["bid"]), 2),
            "ask": round(float(best["ask"]), 2),
            "oi": _safe_int(best.get("openInterest", 0)),
            "volume": _safe_int(best.get("volume", 0)),
            "iv_pct": round(iv * 100, 2) if iv > 0 else None,
        }
    except Exception:
        return None

def find_itm_covering_candidates(calls_df, current_price, cost_basis, commission_total, dte_calendar):
    """De la cadena de calls de UN vencimiento, busca TODOS los strikes
    ITM (strike < precio actual) cuya venta ya cubre la pérdida frente al
    COSTE BASE EFECTIVO:

        (strike - cost_basis)*100 + prima*100 - commission_total >= 0

    Devuelve la lista COMPLETA (cada uno con su delta Black-Scholes y su
    % ITM = distancia del strike por debajo del precio), o [] si ninguno
    cubre en este vencimiento."""
    try:
        c = calls_df.copy()
        c["bid"] = pd.to_numeric(c["bid"], errors="coerce").fillna(0)
        c["ask"] = pd.to_numeric(c["ask"], errors="coerce").fillna(0)
        c["mid"] = (c["bid"] + c["ask"]) / 2
        c = c[(c["bid"] > 0) & (c["ask"] > 0) & (c["mid"] > 0)]
        c = c[c["strike"] < current_price]
        if c.empty:
            return []

        c["recovery_dollar"] = (c["strike"] - cost_basis) * 100 + c["mid"] * 100 - commission_total
        c = c[c["recovery_dollar"] >= 0]
        if c.empty:
            return []

        T_years = dte_calendar / 365.0
        out = []
        for _, row in c.iterrows():
            iv = float(row.get("impliedVolatility") or 0)
            strike = float(row["strike"])
            delta = bs_call_delta(current_price, strike, T_years, iv) if iv > 0 else None
            out.append({
                "strike": strike,
                "mid": round(float(row["mid"]), 2),
                "bid": round(float(row["bid"]), 2),
                "ask": round(float(row["ask"]), 2),
                "oi": _safe_int(row.get("openInterest", 0)),
                "volume": _safe_int(row.get("volume", 0)),
                "iv_pct": round(iv * 100, 2) if iv > 0 else None,
                "delta": delta,
                "itm_pct": round((current_price - strike) / current_price * 100, 2),
                "recovery_dollar": round(float(row["recovery_dollar"]), 2),
            })
        return out
    except Exception:
        return []

def _recovery_search(out, ticker, current_price, effective_cost_basis,
                     commission_total, max_dte):
    """NÚCLEO COMÚN de las dos calculadoras de recovery. Recorre los
    vencimientos (hasta max_dte días) y rellena en `out`:

    1) ATM: la covered call ATM que recupera la pérdida frente al coste
       base efectivo. Devuelve all_candidates, first_covering (el
       vencimiento más cercano que cubre), next_after_first, o
       best_effort si ninguno cubre. meets_target indica si alguno cubre.
       Cada candidato ATM lleva también delta e itm_pct (en un ATM puede
       ser ligeramente negativo si el strike queda por encima del precio).

    2) ITM (resultado neto >= 0): itm_all_candidates (todos los ITM que
       cubren; alimenta el desplegable de detalle).

    3) ITM CON MARGEN (resultado neto >= RECOVERY_MIN_MARGIN):
       - itm_margin_candidates: todos los ITM que cumplen el margen.
       - itm_nearest_deep: vencimiento más cercano con algún ITM que
         cumple el margen y, en él, el strike más profundo.
       - itm_deepest: el strike más profundo (más bajo) de todos los
         vencimientos; en empate, el vencimiento más cercano.
       - itm_deepest_per_exp: el más profundo de cada vencimiento.

    El resultado neto de cada candidato es:
        (strike - coste_base_efectivo)*100 + prima*100 - commission_total
    Devuelve el propio dict `out` (con out["error"] informado si falla)."""
    expirations = get_option_expirations(ticker)
    if not expirations:
        out["error"] = "Este ticker no tiene vencimientos de opciones listados en Alpaca."
        return out

    today = date.today()
    valid_exps = sorted([e for e in expirations if today < e <= today + timedelta(days=max_dte)])
    if not valid_exps:
        out["error"] = f"No hay vencimientos dentro de los próximos {max_dte} días para este ticker."
        return out

    candidates = []
    itm_all = []
    for exp in valid_exps:
        calls, _ = get_option_chain(ticker, exp)
        if calls is None or calls.empty:
            continue
        dte = (exp - today).days

        atm = find_atm_call_candidate(calls, current_price)
        if atm is not None:
            recovery_dollar = round(
                (atm["strike"] - effective_cost_basis) * 100 + atm["mid"] * 100 - commission_total, 2
            )
            atm_iv = (atm["iv_pct"] or 0) / 100
            atm_delta = bs_call_delta(current_price, atm["strike"], dte / 365.0, atm_iv) if atm_iv > 0 else None
            candidates.append({
                "expiration": exp,
                "dte": dte,
                "strike": atm["strike"],
                "mid": atm["mid"],
                "bid": atm["bid"],
                "ask": atm["ask"],
                "oi": atm["oi"],
                "volume": atm["volume"],
                "iv_pct": atm["iv_pct"],
                "delta": atm_delta,
                "itm_pct": round((current_price - atm["strike"]) / current_price * 100, 2),
                "recovery_dollar": recovery_dollar,
                "covers_loss": recovery_dollar >= 0,
            })

        itm_candidates = find_itm_covering_candidates(
            calls, current_price, effective_cost_basis, commission_total, dte
        )
        for itm in itm_candidates:
            itm["expiration"] = exp
            itm["dte"] = dte
        itm_all.extend(itm_candidates)

    # Garantiza itm_pct en TODOS los candidatos ITM (por si la función de
    # búsqueda no lo incluyera): evita KeyError al renderizar.
    for itm in itm_all:
        if "itm_pct" not in itm or itm["itm_pct"] is None:
            itm["itm_pct"] = round((current_price - itm["strike"]) / current_price * 100, 2)

    if not candidates:
        out["error"] = "No se encontraron cadenas de calls válidas en ningún vencimiento disponible."
        return out

    out["all_candidates"] = candidates
    covering = [c for c in candidates if c["covers_loss"]]

    if covering:
        first = covering[0]
        idx = candidates.index(first)
        out["first_covering"] = first
        out["next_after_first"] = candidates[idx + 1] if idx + 1 < len(candidates) else None
        out["meets_target"] = True
    else:
        out["best_effort"] = max(candidates, key=lambda c: c["recovery_dollar"])
        out["meets_target"] = False

    out["itm_all_candidates"] = itm_all

    # ── ITM con margen mínimo (comisiones + slippage) ─────────────────
    margin_list = [c for c in itm_all if c["recovery_dollar"] >= RECOVERY_MIN_MARGIN]
    out["itm_margin_candidates"] = margin_list

    if margin_list:
        # Más profundo = strike más bajo. Empate: vencimiento más cercano.
        out["itm_deepest"] = sorted(margin_list, key=lambda c: (c["strike"], c["dte"]))[0]

        # Vencimiento más cercano con algún ITM válido; en él, el más profundo
        # (empate: mayor resultado neto).
        nearest_dte = min(c["dte"] for c in margin_list)
        in_nearest = [c for c in margin_list if c["dte"] == nearest_dte]
        out["itm_nearest_deep"] = sorted(
            in_nearest, key=lambda c: (c["strike"], -c["recovery_dollar"])
        )[0]

        # El más profundo de CADA vencimiento (para la tabla desplegable)
        per_exp = {}
        for c in margin_list:
            cur = per_exp.get(c["expiration"])
            if cur is None or c["strike"] < cur["strike"]:
                per_exp[c["expiration"]] = c
        out["itm_deepest_per_exp"] = [per_exp[k] for k in sorted(per_exp.keys())]
    else:
        out["itm_deepest"] = None
        out["itm_nearest_deep"] = None
        out["itm_deepest_per_exp"] = []

    return out

def build_recovery_calculator(ticker, assignment_price, premium_received=0.0,
                               commission_total=0.0, max_dte=RECOVERY_MAX_DTE):
    """RECOVERY ASIGNACIÓN. Tras una asignación de CSP, busca covered calls
    para recuperar la pérdida.

    COSTE BASE EFECTIVO:
        coste_base_efectivo = assignment_price - premium_received
                               + commission_total / 100
    (premium_received es POR ACCIÓN; commission_total es el importe TOTAL
    del contrato). Cada candidato de recovery resta además su propia
    comisión (se asume igual a la del CSP)."""
    out = {"ticker": ticker, "error": None, "current_price": None,
           "assignment_price": assignment_price,
           "premium_received": premium_received,
           "commission_total": commission_total}

    data = get_daily_data(ticker)
    if data is None:
        out["error"] = "Sin datos diarios suficientes para este ticker."
        return out
    fallback_price = float(data["Close"].iloc[-1])
    current_price = get_live_price(ticker, fallback_price)
    out["current_price"] = current_price

    effective_cost_basis = assignment_price - premium_received + (commission_total / 100)
    out["effective_cost_basis"] = round(effective_cost_basis, 2)

    if current_price >= effective_cost_basis:
        out["error"] = (
            "El precio actual ya está en o por encima de tu coste base efectivo "
            f"(${effective_cost_basis:.2f}, tras descontar la prima cobrada y la "
            "comisión del CSP) — no hay pérdida que recuperar con esta calculadora."
        )
        return out

    loss_per_share = effective_cost_basis - current_price
    out["loss_per_share"] = round(loss_per_share, 2)
    out["loss_dollar"] = round(loss_per_share * 100, 2)

    return _recovery_search(out, ticker, current_price, effective_cost_basis,
                            commission_total, max_dte)

def _recovery_search_put(out, ticker, current_price, loss_total_dollar, max_dte):
    """RECOVERY POSICIÓN SIN ACCIONES: busca cash secured puts OTM/ATM cuya
    PRIMA recupera la pérdida. Resultado neto por contrato:
        prima*100 - pérdida_total
    Usa las mismas claves de salida que _recovery_search (para reutilizar
    render_recovery_options) y marca out["mode"] = "put".
      - ATM = el strike MÁS CERCANO por debajo (o igual) al precio
        (intrínseco 0, toda la prima es extrínseco).
      - Las claves 'itm_*' guardan aquí los OTM con resultado neto >=
        RECOVERY_MIN_MARGIN.
      - Más profundo = strike más bajo (mayor % OTM)."""
    out["mode"] = "put"
    expirations = get_option_expirations(ticker)
    if not expirations:
        out["error"] = "Este ticker no tiene vencimientos de opciones listados en Alpaca."
        return out

    today = date.today()
    valid_exps = sorted([e for e in expirations if today < e <= today + timedelta(days=max_dte)])
    if not valid_exps:
        out["error"] = f"No hay vencimientos dentro de los próximos {max_dte} días para este ticker."
        return out

    candidates, otm_all = [], []
    for exp in valid_exps:
        _, puts = get_option_chain(ticker, exp)
        if puts is None or puts.empty:
            continue
        dte = (exp - today).days

        p = puts.copy()
        p["bid"] = pd.to_numeric(p["bid"], errors="coerce").fillna(0)
        p["ask"] = pd.to_numeric(p["ask"], errors="coerce").fillna(0)
        p["mid"] = (p["bid"] + p["ask"]) / 2
        p = p[(p["bid"] > 0) & (p["ask"] > 0) & (p["mid"] > 0) & (p["strike"] <= current_price)]
        if p.empty:
            continue

        rows = []
        for _, r in p.iterrows():
            iv = pd.to_numeric(r.get("impliedVolatility"), errors="coerce")
            iv = 0.0 if pd.isna(iv) else float(iv)
            strike = float(r["strike"])
            net = round(float(r["mid"]) * 100 - loss_total_dollar, 2)
            rows.append({
                "expiration": exp, "dte": dte, "strike": strike,
                "mid": round(float(r["mid"]), 2),
                "bid": round(float(r["bid"]), 2),
                "ask": round(float(r["ask"]), 2),
                "oi": _safe_int(r.get("openInterest", 0)),
                "volume": _safe_int(r.get("volume", 0)),
                "iv_pct": round(iv * 100, 2) if iv > 0 else None,
                "delta": bs_put_delta(current_price, strike, dte / 365.0, iv) if iv > 0 else None,
                "otm_pct": round((current_price - strike) / current_price * 100, 2),
                "capital": round(strike * 100, 2),
                "recovery_dollar": net,
                "covers_loss": net >= 0,
            })

        candidates.append(max(rows, key=lambda c: c["strike"]))      # ATM (el más cercano)
        otm_all.extend(c for c in rows if c["covers_loss"])

    if not candidates:
        out["error"] = "No se encontraron cadenas de puts válidas en ningún vencimiento disponible."
        return out

    out["all_candidates"] = candidates
    covering = [c for c in candidates if c["covers_loss"]]
    if covering:
        first = covering[0]
        idx = candidates.index(first)
        out["first_covering"] = first
        out["next_after_first"] = candidates[idx + 1] if idx + 1 < len(candidates) else None
        out["meets_target"] = True
    else:
        out["best_effort"] = max(candidates, key=lambda c: c["recovery_dollar"])
        out["meets_target"] = False

    out["itm_all_candidates"] = otm_all
    margin_list = [c for c in otm_all if c["recovery_dollar"] >= RECOVERY_MIN_MARGIN]
    out["itm_margin_candidates"] = margin_list

    if margin_list:
        out["itm_deepest"] = sorted(margin_list, key=lambda c: (c["strike"], c["dte"]))[0]
        nearest_dte = min(c["dte"] for c in margin_list)
        in_nearest = [c for c in margin_list if c["dte"] == nearest_dte]
        out["itm_nearest_deep"] = sorted(in_nearest, key=lambda c: (c["strike"], -c["recovery_dollar"]))[0]
        per_exp = {}
        for c in margin_list:
            cur = per_exp.get(c["expiration"])
            if cur is None or c["strike"] < cur["strike"]:
                per_exp[c["expiration"]] = c
        out["itm_deepest_per_exp"] = [per_exp[k] for k in sorted(per_exp)]
    else:
        out["itm_deepest"] = None
        out["itm_nearest_deep"] = None
        out["itm_deepest_per_exp"] = []
    return out

def build_recovery_position_calculator(ticker, loss_total_dollar, has_shares=True,
                                       max_dte=RECOVERY_MAX_DTE):
    """RECOVERY POSICIÓN. Pérdida latente TOTAL en $ (positivo, p. ej. 38),
    1 contrato = 100 acciones. Sin comisión.
    - has_shares=True: tienes las acciones → covered calls ATM/ITM.
      Coste base efectivo = precio_en_vivo + pérdida_total / 100.
    - has_shares=False: no tienes acciones → cash secured puts ATM/OTM cuya
      prima recupera la pérdida (neto = prima*100 - pérdida)."""
    out = {"ticker": ticker, "error": None, "current_price": None,
           "mode": "call" if has_shares else "put",
           "loss_dollar": round(float(loss_total_dollar), 2),
           "loss_per_share": round(float(loss_total_dollar) / 100, 4),
           "commission_total": 0.0}

    if loss_total_dollar is None or loss_total_dollar <= 0:
        out["error"] = "La pérdida debe ser un importe positivo (por ejemplo, 38)."
        return out

    data = get_daily_data(ticker)
    if data is None:
        out["error"] = "Sin datos diarios suficientes para este ticker."
        return out
    fallback_price = float(data["Close"].iloc[-1])
    current_price = get_live_price(ticker, fallback_price)
    out["current_price"] = current_price

    if not has_shares:
        return _recovery_search_put(out, ticker, current_price, float(loss_total_dollar), max_dte)

    loss_per_share = float(loss_total_dollar) / 100
    effective_cost_basis = current_price + loss_per_share
    out["effective_cost_basis"] = round(effective_cost_basis, 2)

    return _recovery_search(out, ticker, current_price, effective_cost_basis,
                            0.0, max_dte)

def _itm_rows(cands, mode="call"):
    """Filas para los desplegables de detalle (ITM en calls, OTM en puts)."""
    is_put = mode == "put"
    rows = []
    for c in cands:
        pct = c.get("otm_pct") if is_put else c.get("itm_pct")
        row = {
            "Opción": "PUT" if is_put else "CALL",
            "Vencimiento": c["expiration"].strftime("%d %b %Y"),
            "DTE": c["dte"],
            "Strike OTM" if is_put else "Strike ITM": f"${c['strike']:.2f}",
            "% OTM" if is_put else "% ITM": f"{pct:.2f}%" if pct is not None else "—",
            "Mid": f"${c['mid']:.2f}",
            "Delta": f"{c['delta']:.3f}" if c.get("delta") is not None else "—",
            "IV %": f"{c['iv_pct']:.2f}%" if c.get("iv_pct") else "—",
            "OI": c["oi"],
            "Volumen": c["volume"],
        }
        if is_put:
            row["Capital requerido"] = f"${c['capital']:,.0f}"
        row["Resultado neto"] = f"${c['recovery_dollar']:.2f}"
        rows.append(row)
    return rows

def _recovery_rows(rr):
    """Filas de la TABLA UNIFICADA de recovery (mismas columnas para ATM e
    ITM/OTM). Orden: ATM más cercano que cubre, ATM siguiente, ITM/OTM más
    cercano y ITM/OTM más profundo (si coinciden, una sola fila combinada).
    En modo put se añade 'Capital requerido' y el % es OTM."""
    rows = []
    is_put = rr.get("mode") == "put"
    side = "OTM" if is_put else "ITM"
    pct_key = "otm_pct" if is_put else "itm_pct"

    def add(label, tipo, c):
        pct = c.get(pct_key)
        delta = c.get("delta")
        row = {
            "Selección": label,
            "Opción": "PUT" if is_put else "CALL",
            "Tipo": tipo,
            "Vencimiento": c["expiration"].strftime("%d %b %Y"),
            "DTE": c["dte"],
            "Strike": f"${c['strike']:.2f}",
            f"% {side}": f"{pct:.2f}%" if pct is not None else "—",
            "Delta": f"{delta:.3f}" if delta is not None else "—",
            "Prima Mid": f"${c['mid']:.2f}",
        }
        if is_put:
            row["Capital requerido"] = f"${c['capital']:,.0f}"
        row.update({
            "Resultado neto": f"${c['recovery_dollar']:.2f}",
            "¿Cubre?": "✅" if c["recovery_dollar"] >= 0 else "❌",
            "IV %": f"{c['iv_pct']:.2f}%" if c.get("iv_pct") else "—",
            "OI": c["oi"],
            "Volumen": c["volume"],
        })
        rows.append(row)

    # ── ATM ───────────────────────────────────────────────────────────
    if rr.get("meets_target"):
        add("🥇 Vencimiento más cercano que cubre", "ATM", rr["first_covering"])
        nxt = rr.get("next_after_first")
        if nxt:
            add("🥈 Siguiente vencimiento (comparar)", "ATM", nxt)
    elif rr.get("best_effort"):
        add("⚠️ Mejor ATM disponible (no cubre)", "ATM", rr["best_effort"])

    # ── ITM / OTM con margen ──────────────────────────────────────────
    near = rr.get("itm_nearest_deep")
    deep = rr.get("itm_deepest")
    m = f"margen ≥ ${RECOVERY_MIN_MARGIN:.0f}"
    if near and deep and near["expiration"] == deep["expiration"] and near["strike"] == deep["strike"]:
        add(f"📅🏆 {side} más cercano y más profundo ({m})", side, deep)
    else:
        if near:
            add(f"📅 {side} más cercano ({m})", side, near)
        if deep:
            add(f"🏆 {side} más profundo ({m})", side, deep)

    return rows

def render_recovery_options(rr):
    """Bloque de resultados COMÚN a las calculadoras de recovery (calls y
    puts): banner de estado, TABLA UNIFICADA (ATM + ITM/OTM con margen) y
    tablas desplegables de detalle. Se llama solo si rr no tiene error."""
    is_put = rr.get("mode") == "put"
    mode = "put" if is_put else "call"
    side = "OTM" if is_put else "ITM"
    leg = "put ATM" if is_put else "ATM"

    if rr.get("meets_target"):
        first = rr["first_covering"]
        st.success(
            f"✅ Con vencimiento **{first['expiration'].strftime('%d %b %Y')}** "
            f"(DTE={first['dte']}) ya recuperas la pérdida completa con el {leg}."
        )
    else:
        best = rr["best_effort"]
        st.error(
            f"🔴 Ningún vencimiento dentro de {RECOVERY_MAX_DTE} días cubre la "
            f"pérdida completa con el {leg}. El mejor disponible es "
            f"**{best['expiration'].strftime('%d %b %Y')}** (DTE={best['dte']}), "
            f"strike {'put ' if is_put else 'ATM '}${best['strike']:.2f}, prima ${best['mid']:.2f} — "
            f"resultado neto **${best['recovery_dollar']:.2f}** "
            f"(sigues perdiendo ${-best['recovery_dollar']:.2f})."
        )

    st.markdown("##### 📊 Comparativa de opciones de recovery")
    rows = _recovery_rows(rr)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if is_put:
        st.caption(
            f"Sin acciones: la pérdida se recupera SOLO con la prima del put "
            f"(neto = prima×100 − pérdida). ATM = strike más cercano por debajo del "
            f"precio (máxima prima). OTM = strikes por debajo del precio con resultado "
            f"neto ≥ ${RECOVERY_MIN_MARGIN:.0f} (colchón para comisiones y slippage), "
            f"en todos los vencimientos hasta {RECOVERY_MAX_DTE} días. 'OTM más cercano' = "
            f"el más profundo del primer vencimiento válido; 'OTM más profundo' = el "
            f"strike más bajo (mayor % OTM) de cualquier vencimiento: más colchón, menos "
            f"prima. Si te asignan, compras 100 acciones al strike (capital = strike×100) "
            f"y tu coste base sería strike − prima."
        )
    else:
        st.caption(
            f"ATM = strike más cercano al precio (máximo extrínseco). ITM = strikes por debajo "
            f"del precio con resultado neto ≥ ${RECOVERY_MIN_MARGIN:.0f} (colchón para comisiones "
            f"y slippage), buscando en todos los vencimientos hasta {RECOVERY_MAX_DTE} días. "
            f"'ITM más cercano' = el más profundo del primer vencimiento válido; 'ITM más profundo' "
            f"= el strike más bajo (mayor % ITM) de cualquier vencimiento: más protección a la baja, "
            f"con menos extrínseco y más probabilidad de asignación. En un ATM, el % ITM puede ser "
            f"ligeramente negativo si el strike queda por encima del precio."
        )
    if rr.get("meets_target") and not rr.get("next_after_first"):
        st.caption("ℹ️ No hay otro vencimiento ATM disponible dentro del rango para comparar.")
    if not rr.get("itm_nearest_deep") and not rr.get("itm_deepest"):
        st.info(
            f"Ningún strike {side} alcanza un resultado neto de ${RECOVERY_MIN_MARGIN:.0f} "
            f"en ningún vencimiento dentro de {RECOVERY_MAX_DTE} días."
        )

    with st.expander("📋 Ver todos los vencimientos analizados (ATM)"):
        atm_rows = [{
            "Opción": "PUT" if is_put else "CALL",
            "Vencimiento": c["expiration"].strftime("%d %b %Y"),
            "DTE": c["dte"],
            "Strike ATM": f"${c['strike']:.2f}",
            "Mid": f"${c['mid']:.2f}",
            "IV %": f"{c['iv_pct']:.2f}%" if c["iv_pct"] else "—",
            "OI": c["oi"],
            "Volumen": c["volume"],
            "Resultado neto": f"${c['recovery_dollar']:.2f}",
            "¿Cubre?": "✅" if c["covers_loss"] else "❌",
        } for c in rr["all_candidates"]]
        st.dataframe(pd.DataFrame(atm_rows), use_container_width=True, hide_index=True)

    per_exp = rr.get("itm_deepest_per_exp") or []
    if per_exp:
        with st.expander(f"📋 {side} más profundo de cada vencimiento (margen ≥ ${RECOVERY_MIN_MARGIN:.0f})"):
            st.dataframe(pd.DataFrame(_itm_rows(per_exp, mode)), use_container_width=True, hide_index=True)

    itm_all = rr.get("itm_all_candidates") or []
    if itm_all:
        with st.expander(f"📋 Ver todos los candidatos {side} que cubren la pérdida (≥ $0)"):
            sorted_all = sorted(itm_all, key=lambda x: (x["dte"], -x["strike"]))
            st.dataframe(pd.DataFrame(_itm_rows(sorted_all, mode)), use_container_width=True, hide_index=True)

# ======================================================================
# 5a. FASE 1 — precio diario + SMA30/SMA200 (paralela)
# ======================================================================

def phase1_price_filter(ticker, params):
    try:
        data = get_daily_data(ticker)
        if data is None:
            return None, "no_daily_data"

        close = data["Close"]
        current_price = float(close.iloc[-1])
        _record_price(ticker, current_price)

        if not (params["min_price"] <= current_price <= params["max_price"]):
            _record_debug("price_out_of_range", f"{ticker}: precio calculado = {current_price}")
            return None, "price_out_of_range"

        trend = get_trend_info(close)
        if trend is None:
            return None, "sma_unavailable"

        if params["use_sma30_filter"] and not trend["above_sma30"]:
            return None, "below_sma30"
        if params["use_sma200_filter"] and not trend["above_sma200"]:
            return None, "below_sma200"

        rv = get_rv10(close)

        return {
            "Ticker": ticker,
            "current_price": round(current_price, 2),
            "sma30": trend["sma30"],
            "dist_sma30_pct": trend["dist_sma30_pct"],
            "sma200": trend["sma200"],
            "dist_sma200_pct": trend["dist_sma200_pct"],
            "rv": rv,
        }, "ok"
    except Exception as e:
        _record_debug("error", f"{ticker}: {e}")
        return None, "error"

# ======================================================================
# 5b. FASE 2 — opciones (SECUENCIAL, sin threads)
# ======================================================================

def phase2_options_filter(survivor, params):
    """Datos de opciones (vencimientos + cadena de puts) vía Alpaca.
    Devuelve (LISTA de filas, motivo): una fila por strike que cumple.
    Si show_all_strikes está desactivado, la lista tiene un solo elemento
    (el más seguro)."""
    ticker = survivor["Ticker"]
    fallback_price = survivor["current_price"]
    target_date = params["target_expiration_date"]
    entry_date = params["entry_date"]
    try:
        if params["use_earnings_filter"] or params["use_dividend_filter"]:
            cal_info = get_earnings_and_dividend_info(ticker)
        else:
            cal_info = {"earnings_date": None, "ex_div_date": None, "div_amount": None}

        if params["use_earnings_filter"] and has_earnings_in_period(cal_info["earnings_date"], entry_date, target_date):
            return None, "earnings_in_period"

        expirations = get_option_expirations(ticker)
        if not expirations:
            return None, "no_expirations"

        if not has_weekly_options(expirations):
            return None, "no_weekly_options"

        if target_date not in expirations:
            return None, "no_expiration_exact_dte"

        exp_str = target_date.isoformat()
        dte = (target_date - date.today()).days

        current_price = get_live_price(ticker, fallback_price)

        calls, puts = get_option_chain(ticker, target_date)
        if puts is None or puts.empty:
            return None, "no_puts_chain"

        # PCR: solo informativo (ya no filtra)
        pcr = compute_pcr(calls, puts, current_price) if calls is not None and not calls.empty else None

        candidates = find_put_candidates(
            puts, current_price, dte,
            params["premium_min"], params["premium_max"],
            params["use_oi_filter"], params["min_oi"],
            params["use_spread_filter"], params["spread_max_pct"],
            diagnostic_mode=params["diagnostic_mode"],
        )
        if not candidates:
            return None, "no_put_candidate"

        # Filtro de dividendos POR STRIKE (el colchón OTM cambia en cada uno)
        if params["use_dividend_filter"]:
            candidates = [
                c for c in candidates
                if not has_dividend_gap_risk(
                    cal_info["ex_div_date"], cal_info["div_amount"],
                    entry_date, target_date, current_price - c["strike"],
                )
            ]
            if not candidates:
                return None, "dividend_risk"

        # Selección: solo el más seguro, o todos (con tope opcional).
        # 'candidates' ya viene ordenada del más seguro al más cercano.
        if not params["show_all_strikes"]:
            candidates = candidates[:1]
        else:
            max_n = params.get("max_strikes_per_ticker", 0)
            if max_n and max_n > 0:
                candidates = candidates[:max_n]

        # Skew25 del ticker (una vez por ticker, sin red: usa la cadena ya
        # descargada). Informativo; se filtra solo si se activa en resultados.
        skew25 = compute_skew25(calls, puts, current_price, dte)

        rows = []
        for cand in candidates:
            iv_rv_ratio = (
                round(cand["iv_pct"] / survivor["rv"], 3)
                if (cand["iv_pct"] and survivor["rv"] and survivor["rv"] > 0) else None
            )
            rows.append({
                "Ticker": ticker,
                "Precio": round(current_price, 2),
                "Vencimiento": exp_str,
                "DTE": dte,
                "Strike": cand["strike"],
                "OTM_%": cand["otm_pct"],
                "Retorno_Capital_%": cand["premium_pct"],
                "Prima_Mid": cand["mid"],
                "Bid": cand["bid"],
                "Ask": cand["ask"],
                "Capital_Requerido": round(cand["strike"] * 100, 2),
                "Delta": cand["delta"],
                "IV_%": cand["iv_pct"],
                "RV_%": survivor["rv"],
                "IV_RV": iv_rv_ratio,
                "Skew25": skew25,
                "OI": cand["oi"],
                "Volumen": cand["volume"],
                "Spread_%": cand["spread_pct"],
                "SMA30": survivor["sma30"],
                "Dist_SMA30_%": survivor["dist_sma30_pct"],
                "SMA200": survivor["sma200"],
                "Dist_SMA200_%": survivor["dist_sma200_pct"],
                "PCR": pcr,
            })
        return rows, "ok"
    except Exception as e:
        _record_debug("error", f"{ticker}: {e}")
        return None, "error"

# ======================================================================
# 6. ORQUESTADOR: Fase 1 (paralela) → Fase 2 (secuencial)
# ======================================================================

def run_screener(tickers, params, progress_bar, status_text):
    _reset_debug()
    funnel = {r: 0 for r in REASON_ORDER}
    total = len(tickers)

    status_text.text(f"🔍 Fase 1/2 — precio y tendencia: 0/{total}")
    survivors = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(phase1_price_filter, t, params): t for t in tickers}
        done = 0
        for future in as_completed(futures):
            done += 1
            progress_bar.progress(done / total * 0.5)
            status_text.text(f"🔍 Fase 1/2 — precio y tendencia: {done}/{total} · supervivientes: {len(survivors)}")
            r, reason = None, "error"
            try:
                r, reason = future.result(timeout=SOCKET_TIMEOUT + 10)
            except Exception as e:
                _record_debug("error", f"timeout/fallo esperando resultado: {e}")
            funnel[reason] = funnel.get(reason, 0) + 1
            if r is not None:
                survivors.append(r)

    results = []
    tickers_ok = 0
    n_survivors = len(survivors)
    for i, s in enumerate(survivors, start=1):
        progress_bar.progress(0.5 + (i / max(n_survivors, 1)) * 0.5)
        status_text.text(
            f"🔍 Fase 2/2 — opciones: {i}/{n_survivors} ({s['Ticker']}) · "
            f"tickers: {tickers_ok} · strikes: {len(results)}"
        )
        rows, reason = phase2_options_filter(s, params)
        funnel[reason] = funnel.get(reason, 0) + 1   # el embudo cuenta TICKERS
        if rows:
            tickers_ok += 1
            results.extend(rows)

    status_text.text(f"✅ Completado: {len(results)} strikes en {tickers_ok} tickers")

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(["OTM_%", "Ticker"], ascending=[False, True]).reset_index(drop=True)

    with _debug_lock:
        debug_snapshot = {k: list(v) for k, v in _debug_samples.items()}
        price_snapshot = list(_price_samples)

    return df, funnel, debug_snapshot, price_snapshot

def reset_everything():
    get_daily_data.clear()
    get_option_expirations.clear()
    get_market_trend.clear()
    get_earnings_and_dividend_info.clear()
    get_cboe_weeklys_tickers.clear()
    for key in ("results", "funnel", "debug_snapshot", "price_snapshot",
                "scan_ts", "scanned_total"):
        st.session_state.pop(key, None)

# ======================================================================
# 7. GRÁFICO DE PRECIO (con todos los strikes del mismo ticker)
# ======================================================================

def plot_price(ticker, strikes_df=None, days=120):
    """Velas + SMA30/SMA200. Si strikes_df (filas de UN ticker con columnas
    Strike, Retorno_Capital_%, OTM_%, Precio) viene informado, dibuja una
    línea horizontal por strike (color según la prima %: ámbar = menos,
    verde = más), la línea del precio actual y una banda con el rango de
    strikes. Zoom por defecto a los últimos `days` días."""
    try:
        data = get_daily_data(ticker)
        if data is None:
            return None
        data = data.copy()
        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_localize(None)

        sma30 = data["Close"].rolling(30).mean()
        sma200 = data["Close"].rolling(200).mean()

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"], name=ticker,
            increasing_line_color="#6daa45", decreasing_line_color="#dd6974",
        ))
        fig.add_trace(go.Scatter(x=data.index, y=sma30, mode="lines", name="SMA30",
                                 line=dict(color="#e8af34", width=2)))
        fig.add_trace(go.Scatter(x=data.index, y=sma200, mode="lines", name="SMA200",
                                 line=dict(color="#5b9bd5", width=2)))

        x_start = data.index[-1] - pd.Timedelta(days=days)
        x_end = data.index[-1] + pd.Timedelta(days=12)  # margen para etiquetas
        recent = data.iloc[-days:]
        y_vals = [float(recent["Low"].min()), float(recent["High"].max())]

        has_strikes = strikes_df is not None and not strikes_df.empty
        if has_strikes:
            sdf = strikes_df.sort_values("Strike", ascending=False).reset_index(drop=True)
            pmin = sdf["Retorno_Capital_%"].min()
            pmax = sdf["Retorno_Capital_%"].max()
            n = len(sdf)
            label_all = n <= 12  # con muchos strikes, solo etiquetas en los extremos

            # Banda entre el strike más lejano y el más cercano
            if n > 1:
                fig.add_hrect(y0=sdf["Strike"].min(), y1=sdf["Strike"].max(),
                              fillcolor="rgba(109,170,69,0.08)", line_width=0)

            for i, r in sdf.iterrows():
                t = 0.5 if pmax == pmin else (r["Retorno_Capital_%"] - pmin) / (pmax - pmin)
                color = f"rgb({int(232 - 123 * t)},{int(175 - 5 * t)},{int(52 + 17 * t)})"
                show_label = label_all or i == 0 or i == n - 1
                kwargs = {}
                if show_label:
                    kwargs = dict(
                        annotation_text=f"K {r['Strike']:.2f} · {r['Retorno_Capital_%']:.2f}% · OTM {r['OTM_%']:.1f}%",
                        annotation_position="right",
                        annotation_font=dict(size=10, color=color),
                    )
                fig.add_hline(y=r["Strike"], line=dict(color=color, width=1.5, dash="dot"), **kwargs)
                y_vals.append(float(r["Strike"]))

            price_now = float(sdf.iloc[0]["Precio"])
            fig.add_hline(y=price_now, line=dict(color="#ffffff", width=1),
                          annotation_text=f"Precio {price_now:.2f}",
                          annotation_position="left",
                          annotation_font=dict(size=10))
            y_vals.append(price_now)

        pad = (max(y_vals) - min(y_vals)) * 0.05
        fig.update_layout(
            title=f"{ticker} — Precio + SMA30 + SMA200" + (f" + {len(strikes_df)} strikes" if has_strikes else ""),
            template="plotly_dark", height=480,
            xaxis_rangeslider_visible=False, hovermode="x unified",
            xaxis=dict(range=[x_start, x_end]),
            yaxis=dict(range=[min(y_vals) - pad, max(y_vals) + pad]),
            margin=dict(r=170),
        )
        return fig
    except Exception as e:
        logger.warning(f"[plot_price] {ticker}: {e}")
        return None

# ======================================================================
# 7b. FILTRO DE MERCADO: Indicador Trend SP500-NASDAQ
# ======================================================================

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_market_trend():
    """SPX y NASDAQ por encima de la MENOR de sus medias de 100/200
    sesiones, con esa media subiendo, cuentan como alcistas (+1) cada uno;
    si no, bajistas (-1). Suma: +2 Alcista, -2 Bajista, 0 mixto (ffill del
    último valor no-mixto). Devuelve None si falla la descarga."""
    tickers = {"^GSPC": "SPX", "^IXIC": "NAS", "VTI": "VTI"}
    end = datetime.now() + timedelta(days=1)
    start = datetime(2015, 1, 1)
    closes = {}
    try:
        for tk, name in tickers.items():
            h = yf.Ticker(tk).history(start=start, end=end, interval="1d", auto_adjust=False)
            if h is None or h.empty:
                logger.warning(f"[market_trend] {tk}: descarga vacía")
                return None
            closes[name] = h["Close"]

        df = pd.concat(closes, axis=1).dropna(how="any")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if len(df) < 205:
            return None

        df["SPX_MA100"] = df["SPX"].rolling(100).mean()
        df["SPX_MA200"] = df["SPX"].rolling(200).mean()
        df["NAS_MA100"] = df["NAS"].rolling(100).mean()
        df["NAS_MA200"] = df["NAS"].rolling(200).mean()
        df["VTI_MA100"] = df["VTI"].rolling(100).mean()
        df["VTI_MA200"] = df["VTI"].rolling(200).mean()

        df["SPX_Med"] = np.minimum(df["SPX_MA100"], df["SPX_MA200"])
        df["NAS_Med"] = np.minimum(df["NAS_MA100"], df["NAS_MA200"])

        df["SPX_Tendencia"] = np.where(
            (df["SPX"] > df["SPX_Med"]) & (df["SPX_Med"] > df["SPX_Med"].shift(1)), 1, -1)
        df["NAS_Tendencia"] = np.where(
            (df["NAS"] > df["NAS_Med"]) & (df["NAS_Med"] > df["NAS_Med"].shift(1)), 1, -1)

        df["Tendencia"] = df["SPX_Tendencia"] + df["NAS_Tendencia"]
        df["Tendencia"] = df["Tendencia"].replace(0, np.nan).ffill()
        df["Tendencia"] = df["Tendencia"].apply(
            lambda x: 2 if x == 2 else (0 if x == 0 else (-2 if x == -2 else np.nan)))
        df = df.dropna(subset=["Tendencia"])
        if df.empty:
            return None

        start_year = datetime(datetime.now().year, 1, 1)
        df_plot = df[df.index >= start_year]
        if len(df_plot) < 20:
            df_plot = df.tail(150)

        last_trend = df["Tendencia"].iloc[-1]
        trend_label = "Alcista" if last_trend == 2 else ("Bajista" if last_trend == -2 else "Neutral")

        cambios = df[df["Tendencia"] != df["Tendencia"].shift(1)]
        trend_since = cambios.index[-1] if not cambios.empty else df.index[0]

        return {
            "trend_label": trend_label,
            "trend_value": float(last_trend),
            "trend_since": trend_since,
            "df_plot": df_plot,
        }
    except Exception as e:
        logger.warning(f"[market_trend] error: {e}")
        return None

def plot_market_trend(mt):
    """VTI coloreado verde/rojo/ámbar según Tendencia, con MA100/MA200."""
    df_plot = mt["df_plot"].copy()
    color_map = {2: "#6daa45", -2: "#dd6974", 0: "#e8af34"}

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["VTI_MA100"], mode="lines",
                              name="MA 100", line=dict(color="#999999", dash="dash", width=1)))
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["VTI_MA200"], mode="lines",
                              name="MA 200", line=dict(color="#5b9bd5", dash="dash", width=1)))

    df_plot["block"] = (df_plot["Tendencia"] != df_plot["Tendencia"].shift()).cumsum()
    first_block = True
    for _, seg in df_plot.groupby("block"):
        color = color_map.get(seg["Tendencia"].iloc[0], "#999999")
        fig.add_trace(go.Scatter(
            x=seg.index, y=seg["VTI"], mode="lines",
            line=dict(color=color, width=2),
            name="Tendencia", showlegend=first_block,
            legendgroup="tendencia",
        ))
        first_block = False

    fig.update_layout(
        title="VTI — Indicador Trend SP500-NASDAQ",
        template="plotly_dark", height=420,
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
    )
    return fig

def render_market_filter():
    """Apartado inicial 'Filtro de Mercado': calcula y grafica el
    indicador, y guarda en session_state si el mercado está alcista (o si
    el usuario ha decidido anular el bloqueo)."""
    st.markdown("### 📈 Filtro de Mercado")
    st.caption(
        "Indicador Trend SP500-NASDAQ: alcista cuando el S&P 500 y el Nasdaq "
        "Composite cotizan por encima de la menor de sus medias de 100/200 "
        "sesiones, y esa media está subiendo. Si el mercado no está alcista, "
        "el escáner queda bloqueado por defecto."
    )

    mt = get_market_trend()
    if mt is None:
        st.warning(
            "⚠️ No se pudo calcular el indicador de mercado (fallo de datos de "
            "SPX/NASDAQ/VTI). El escáner queda desbloqueado por no poder "
            "confirmar el estado del mercado — revísalo manualmente."
        )
        st.session_state["market_bullish"] = True
        st.session_state["market_override"] = False
        st.divider()
        return

    trend_label = mt["trend_label"]
    since_txt = mt["trend_since"].strftime("%d %b %Y")

    if trend_label == "Alcista":
        st.success(f"🟢 **Mercado ALCISTA** desde {since_txt}")
        st.session_state["market_bullish"] = True
    elif trend_label == "Bajista":
        st.error(
            f"🔴 **Mercado BAJISTA** desde {since_txt} — el indicador no "
            f"recomienda abrir posiciones nuevas ahora mismo."
        )
        st.session_state["market_bullish"] = False
    else:
        st.warning(f"🟡 **Mercado NEUTRAL** desde {since_txt}")
        st.session_state["market_bullish"] = False

    st.plotly_chart(plot_market_trend(mt), use_container_width=True)

    if not st.session_state["market_bullish"]:
        st.session_state["market_override"] = st.checkbox(
            "⚠️ Anular el filtro de mercado y escanear igualmente (bajo tu responsabilidad)",
            value=st.session_state.get("market_override", False),
        )
    else:
        st.session_state["market_override"] = False

    st.divider()

# ======================================================================
# 8. INTERFAZ STREAMLIT
# ======================================================================

def main():
    st.set_page_config(page_title="Cash Secured Put Screener", page_icon="🛡️", layout="wide")

    if not check_password():
        st.stop()

    st.title("🛡️ Cash Secured Put Screener")
    st.markdown(
        "**Objetivo: prima mínima semanal (% del strike, retorno sobre capital) · "
        "Vencimiento EXACTO (sin tolerancia) · "
        "Todos los strikes que cumplen, del más seguro (mayor OTM%) al más cercano**"
    )
    st.caption(
        "⚙️ Puts OTM/ATM vía Alpaca · filtros opcionales de SMA30/SMA200 · "
        "OI y spread mínimos opcionales · precio diario/SMA vía yfinance"
    )

    col_title, col_reset = st.columns([5, 1])
    with col_reset:
        if st.button("🧹 Resetear Todo", use_container_width=True,
                      help="Vacía el caché de precios y vencimientos de Alpaca, y borra "
                           "los resultados del último escaneo."):
            reset_everything()
            st.success("Caché y resultados borrados — listo para un escaneo limpio.")
            st.rerun()

    st.divider()

    render_market_filter()

    # ── Universo ───────────────────────────────────────────────────────
    st.markdown("### 📂 Universo de Tickers")
    col_info, col_btn = st.columns([4, 1])
    with col_btn:
        if st.button("🔄 Actualizar Universo", type="primary", use_container_width=True):
            with st.spinner("Reconstruyendo universo (incluye descarga de Cboe Weeklys)..."):
                df_universe, meta = refresh_universe()
                st.session_state["df_universe"] = df_universe
                st.session_state["meta_universe"] = meta

    if "df_universe" not in st.session_state:
        with st.spinner("Cargando universo..."):
            df_universe, meta = get_full_universe()
            st.session_state["df_universe"] = df_universe
            st.session_state["meta_universe"] = meta

    df_universe = st.session_state["df_universe"]
    meta = st.session_state["meta_universe"]
    tickers_all = df_universe["Ticker"].tolist()

    with col_info:
        if meta.get("r1000_ok"):
            if meta.get("cboe_ok"):
                cboe_txt = (
                    f" + Cboe Weeklys nuevos: {meta['cboe_new_count']:,} "
                    f"(de {meta['cboe_total_found']:,} encontrados en el CSV)"
                )
            else:
                cboe_txt = " · ⚠️ CSV de Cboe Weeklys no disponible en este refresco"
            st.success(
                f"✅ **{meta['total_count']:,} tickers** "
                f"(Russell 1000: {meta['r1000_count']:,} + Adicionales: {meta['extra_count']:,}{cboe_txt})"
            )
        else:
            st.warning(f"⚠️ Solo universo adicional: {meta['total_count']:,} tickers")

    st.divider()

    # ── Filtros ────────────────────────────────────────────────────────
    st.markdown("### ⚙️ Parámetros")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**💰 Prima objetivo (% del strike — retorno sobre capital)**")
        use_premium_band = st.checkbox(
            "Usar banda (mín–máx) en vez de solo mínimo", value=False,
            help="Desactivado (por defecto): umbral mínimo, sin techo — pasan todos "
                 "los strikes con prima >= el valor que pongas. Activado: solo pasan "
                 "los strikes cuya prima caiga DENTRO de la banda.",
        )
        if use_premium_band:
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                premium_min = st.number_input("Prima mínima (%)", min_value=0.10, max_value=5.00, value=0.75, step=0.05)
            with pcol2:
                premium_max = st.number_input("Prima máxima (%)", min_value=0.10, max_value=10.00, value=1.10, step=0.05)
            if premium_max < premium_min:
                st.error(f"⚠️ La prima máxima ({premium_max}%) es menor que la mínima ({premium_min}%) — se intercambian.")
                premium_min, premium_max = premium_max, premium_min
            st.caption(f"✅ Banda activa: **{premium_min}% — {premium_max}%**")
        else:
            premium_min = st.number_input(
                "Prima mínima (% del strike, semanal)", min_value=0.10, max_value=5.00,
                value=0.75, step=0.05,
                help="Umbral mínimo: pasan todos los strikes con prima/strike >= este "
                     "valor (retorno sobre el capital comprometido). Como los puts son "
                     "OTM/ATM (intrínseco=0), la prima entera es 'extrínseco'.",
            )
            premium_max = None
            st.caption(f"✅ Umbral activo: **≥ {premium_min}%** (sin techo)")

        st.markdown("**🎯 Strikes por ticker**")
        show_all_strikes = st.checkbox(
            "Mostrar todos los strikes que cumplen (no solo el más seguro)", value=True,
            help="Activado: cada ticker aparece con TODOS sus strikes OTM/ATM que "
                 "cumplen la prima (del más seguro al más cercano al dinero). "
                 "Desactivado: solo el strike más alejado que cumple (1 fila por ticker).",
        )
        max_strikes_per_ticker = st.number_input(
            "Máx. strikes por ticker (0 = sin tope)", min_value=0, max_value=50,
            value=5, step=1, disabled=not show_all_strikes,
            help="Si hay más strikes válidos que este tope, se conservan los más "
                 "seguros (mayor OTM%).",
        )
        if show_all_strikes:
            cap_txt = f"hasta {int(max_strikes_per_ticker)}" if max_strikes_per_ticker > 0 else "sin tope"
            st.caption(f"✅ Se mostrarán todos los strikes que cumplen ({cap_txt} por ticker).")
        else:
            st.caption("ℹ️ Solo se mostrará el strike más seguro de cada ticker.")

        st.markdown("**💲 Precio del subyacente**")
        pcol3, pcol4 = st.columns(2)
        with pcol3:
            min_price = st.number_input("Precio mínimo ($)", min_value=1, max_value=10000, value=15, step=1)
        with pcol4:
            max_price = st.number_input("Precio máximo ($)", min_value=1, max_value=10000, value=50, step=1)
        if min_price > max_price:
            st.error(f"⚠️ El precio mínimo (${min_price:,}) es mayor que el máximo (${max_price:,}) — se intercambian.")
            min_price, max_price = max_price, min_price
        st.caption(f"✅ Rango activo: **${min_price:,} — ${max_price:,}**")

    with c2:
        st.markdown("**💧 Liquidez mínima**")
        use_oi_filter = st.checkbox(
            "Exigir OI mínimo del strike", value=True,
            help="Activado por defecto con un mínimo de 50. El open interest que "
                 "reporta Alpaca viene a veces en 0 o muy bajo para nombres fuera de "
                 "los índices más líquidos, incluso con bid/ask real — desactívalo si "
                 "notas que te descarta candidatos válidos.",
        )
        min_oi = st.number_input("OI mínimo del strike", min_value=10, max_value=10000, value=50, step=50,
                                  disabled=not use_oi_filter)
        if not use_oi_filter:
            st.caption("ℹ️ OI mínimo NO se está aplicando — solo informativo en la tabla.")

        st.markdown("**〰️ Spread bid-ask**")
        use_spread_filter = st.checkbox(
            "Exigir spread ≤ X% de la prima", value=True,
            help="Activado por defecto con un máximo del 70%. Puede excluir strikes "
                 "válidos con spreads anchos pero cotización real: revisa Spread_% "
                 "en la tabla.",
        )
        spread_max_pct = st.number_input("Spread máximo (% de la prima)", min_value=10, max_value=300,
                                          value=70, step=10, disabled=not use_spread_filter)
        if not use_spread_filter:
            st.caption("ℹ️ Spread máximo NO se está aplicando — revisa Spread_% antes de operar.")

        st.markdown("**📆 Periodo de la posición**")
        entry_date = st.date_input(
            "Fecha de entrada", value=date.today(),
            min_value=date.today(), max_value=date.today() + timedelta(days=179),
            format="DD/MM/YYYY",
            help="Día en el que abrirías la posición. Earnings y dividendos se "
                 "comprueban SOLO entre esta fecha y el vencimiento.",
        )
        target_date = st.date_input(
            "Fecha de vencimiento objetivo",
            value=max(entry_date + timedelta(days=7), date.today() + timedelta(days=1)),
            min_value=entry_date + timedelta(days=1), max_value=entry_date + timedelta(days=180),
            format="DD/MM/YYYY",
            help="El ticker debe tener un vencimiento que caiga EXACTAMENTE en este día "
                 "— sin tolerancia ni búsqueda del más cercano. Debe ser posterior a la "
                 "fecha de entrada.",
        )
        if target_date <= entry_date:
            st.error(
                f"⚠️ El vencimiento ({target_date.strftime('%d %b %Y')}) debe ser "
                f"posterior a la entrada ({entry_date.strftime('%d %b %Y')})."
            )
        dte_target = (target_date - date.today()).days
        st.caption(f"📅 Entrada: **{entry_date.strftime('%d %b %Y')}** → Vencimiento: "
                   f"**{target_date.strftime('%d %b %Y')}** (DTE={dte_target} días, exacto).")

    with c3:
        st.markdown("**🎚️ Filtros activables**")
        use_sma30_filter = st.checkbox("Precio > SMA30", value=False,
                                        help="Exige que el precio esté por encima de la media móvil de 30 sesiones.")
        use_sma200_filter = st.checkbox("Precio > SMA200", value=True,
                                         help="Exige que el precio esté por encima de la media móvil de 200 sesiones "
                                              "(tendencia de fondo alcista).")
        use_earnings_filter = st.checkbox(
            "Excluir earnings entre entrada y vencimiento", value=True,
            help="Descarta el ticker si tiene earnings conocidos entre la 'Fecha de "
                 "entrada' y el vencimiento — un gap por sorpresa puede llevarse el "
                 "precio muy por debajo del strike de golpe.",
        )
        use_dividend_filter = st.checkbox(
            "Excluir riesgo de asignación por dividendo", value=True,
            help="Descarta cada STRIKE si hay una fecha ex-dividendo entre entrada y "
                 "vencimiento cuyo importe, por sí solo, sea mayor o igual que su "
                 "colchón OTM (precio - strike) — la caída mecánica del propio "
                 "dividendo en el ex-date podría meter el put en el dinero sin que se "
                 "mueva nada más.",
        )
        diagnostic_mode = st.checkbox(
            "🔬 Modo diagnóstico (ignora el umbral de prima)", value=False,
            help="Devuelve los candidatos OTM aunque su prima no alcance el mínimo "
                 "configurado, para ver los valores reales del mercado.",
        )
        st.caption(
            "Siempre activos (no configurables): bid>0 y ask>0, opciones semanales "
            "listadas, y vencimiento EXACTO en la fecha objetivo (sin tolerancia)."
        )

    params = {
        "premium_min": premium_min,
        "premium_max": premium_max,
        "min_price": min_price,
        "max_price": max_price,
        "use_oi_filter": use_oi_filter,
        "min_oi": min_oi,
        "use_spread_filter": use_spread_filter,
        "spread_max_pct": spread_max_pct,
        "target_expiration_date": target_date,
        "entry_date": entry_date,
        "use_sma30_filter": use_sma30_filter,
        "use_sma200_filter": use_sma200_filter,
        "use_earnings_filter": use_earnings_filter,
        "use_dividend_filter": use_dividend_filter,
        "diagnostic_mode": diagnostic_mode,
        "show_all_strikes": show_all_strikes,
        "max_strikes_per_ticker": int(max_strikes_per_ticker),
    }

    st.divider()

    # ── Escaneo ────────────────────────────────────────────────────────
    st.markdown("### 🚀 Ejecutar Escaneo")

    market_ok = st.session_state.get("market_bullish", True) or st.session_state.get("market_override", False)
    if not market_ok:
        st.error("🔴 Escaneo bloqueado: el Filtro de Mercado no está alcista. Anúlalo arriba si quieres escanear igualmente.")

    with st.expander("🧪 Prueba rápida con universo reducido (opcional)"):
        test_tickers_raw = st.text_input(
            "Tickers de prueba (separados por coma o espacio)", value="",
            placeholder="AAPL, MSFT, NVDA, KO",
        )
    test_tickers = [
        _clean_ticker(t) for t in test_tickers_raw.replace(",", " ").split()
    ] if test_tickers_raw.strip() else []
    test_tickers = [t for t in test_tickers if t]

    scan_universe = test_tickers if test_tickers else tickers_all

    scan_btn = st.button("🎯 INICIAR ESCANEO", type="primary", use_container_width=True,
                          disabled=(len(scan_universe) == 0) or not market_ok)

    if test_tickers:
        st.caption(f"🧪 Modo prueba activo: se escanearán solo **{len(scan_universe)}** tickers.")
    else:
        st.caption(f"ℹ️ Se escanearán **{len(scan_universe):,}** tickers · Fase 1 en paralelo → Fase 2 secuencial.")

    if scan_btn:
        scan_tickers = scan_universe
        if not scan_tickers:
            st.error("⚠️ El universo de tickers está vacío — pulsa 'Actualizar Universo'.")
            return

        progress_bar = st.progress(0)
        status_text = st.empty()
        df_results, funnel, debug_snapshot, price_snapshot = run_screener(
            scan_tickers, params, progress_bar, status_text
        )
        progress_bar.empty()

        st.session_state["results"] = df_results
        st.session_state["funnel"] = funnel
        st.session_state["debug_snapshot"] = debug_snapshot
        st.session_state["price_snapshot"] = price_snapshot
        st.session_state["scan_ts"] = datetime.now()
        st.session_state["scanned_total"] = len(scan_tickers)

        if not df_results.empty:
            n_tk = df_results["Ticker"].nunique()
            st.success(
                f"✅ **{len(df_results)} strikes en {n_tk} tickers** encontrados "
                f"sobre {len(scan_tickers):,} tickers analizados"
            )
        else:
            st.warning("⚠️ Ningún ticker cumplió todos los filtros. Mira el embudo de diagnóstico más abajo.")

    st.divider()

    # ── Embudo de diagnóstico ─────────────────────────────────────────
    if "funnel" in st.session_state:
        with st.expander("🔎 Embudo de diagnóstico (cuántos tickers se descartaron en cada paso)"):
            funnel = st.session_state["funnel"]
            total_scanned = st.session_state["scanned_total"]
            rows = []
            for code in REASON_ORDER:
                n = funnel.get(code, 0)
                if n == 0 and code != "ok":
                    continue
                pct = round(n / total_scanned * 100, 1) if total_scanned else 0
                rows.append({"Motivo": REASON_LABELS[code], "Tickers": n, "% del universo": pct})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            debug_snapshot = st.session_state.get("debug_snapshot", {})
            if debug_snapshot:
                with st.expander("🐛 Ver mensajes de error reales (muestras)"):
                    for code in REASON_ORDER:
                        msgs = debug_snapshot.get(code)
                        if not msgs:
                            continue
                        st.markdown(f"**{REASON_LABELS[code]}**")
                        for m in msgs:
                            st.code(m, language=None)
        st.divider()

    render_results()

    st.divider()

    # ── Calculadora Recovery Asignación (covered call tras asignación de CSP) ──
    st.markdown("### 🔄 Calculadora Recovery Asignación")
    st.caption(
        f"Para un ticker que te acaban de asignar en un CSP: busca la covered call "
        f"ATM (mayor extrínseco) que recupera la pérdida frente a tu COSTE BASE "
        f"EFECTIVO (precio de asignación, ya descontando la prima que cobraste al "
        f"vender el put y la comisión que pagaste), con vencimiento a un máximo de "
        f"{RECOVERY_MAX_DTE} días. Te da en una sola tabla el primer vencimiento ATM "
        f"que ya cubre la pérdida, el siguiente (por si esperar una semana más te "
        f"conviene), y el ITM más cercano y el más profundo que cierran la pérdida "
        f"con un margen de ${RECOVERY_MIN_MARGIN:.0f}."
    )

    rc1, rc2 = st.columns([2, 1.5])
    with rc1:
        recovery_ticker_raw = st.text_input("Ticker asignado", value="", placeholder="AAPL", key="recovery_ticker_input")
    with rc2:
        recovery_assignment_price = st.number_input(
            "Precio de asignación (strike del CSP)", min_value=0.01, max_value=100000.0,
            value=50.0, step=0.5, key="recovery_assignment_price",
        )

    rc3, rc4, rc5 = st.columns([1.5, 1.5, 1])
    with rc3:
        recovery_premium_received = st.number_input(
            "Prima cobrada en el CSP (por acción)", min_value=0.0, max_value=1000.0,
            value=0.0, step=0.01, key="recovery_premium_received",
            help="La prima que ya cobraste al vender el put, por acción (no por "
                 "contrato). Reduce tu coste base efectivo.",
        )
    with rc4:
        recovery_commission_total = st.number_input(
            "Comisión total del CSP ($, se resta)", min_value=0.0, max_value=1000.0,
            value=0.0, step=0.01, key="recovery_commission_total",
            help="Comisión/fee total del bróker al abrir el CSP (importe del "
                 "contrato completo, no por acción). Se asume la misma comisión "
                 "para la covered call de recovery, y se resta también ahí.",
        )
    with rc5:
        st.markdown("&nbsp;")
        recovery_btn = st.button("🔄 Buscar Recovery", use_container_width=True, key="recovery_btn")

    if recovery_btn:
        recovery_ticker = _clean_ticker(recovery_ticker_raw)
        if not recovery_ticker:
            st.error("⚠️ Escribe un ticker válido.")
        else:
            with st.spinner(f"Buscando recovery para {recovery_ticker}..."):
                st.session_state["recovery_calc_result"] = build_recovery_calculator(
                    recovery_ticker, recovery_assignment_price,
                    recovery_premium_received, recovery_commission_total,
                )

    rr = st.session_state.get("recovery_calc_result")
    if rr:
        st.markdown(f"#### 📄 {rr['ticker']}")
        if rr.get("error"):
            st.warning(f"⚠️ {rr['error']}")
        elif rr.get("current_price") is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🎯 Precio de asignación", f"${rr['assignment_price']:.2f}")
            m2.metric(
                "📐 Coste base efectivo", f"${rr['effective_cost_basis']:.2f}",
                help=(
                    f"= Precio de asignación (${rr['assignment_price']:.2f}) - prima "
                    f"cobrada (${rr['premium_received']:.2f}) + comisión/100 "
                    f"(${rr['commission_total'] / 100:.2f})."
                ),
            )
            m3.metric("💲 Precio en vivo", f"${rr['current_price']:.2f}")
            m4.metric("📉 Pérdida no realizada", f"${rr['loss_dollar']:.2f}",
                       delta=f"-{rr['loss_per_share']:.2f}/acción", delta_color="inverse")

            render_recovery_options(rr)

    st.divider()

    # ── Calculadora Recovery Posición (con acciones: covered call · sin acciones: CSP) ──
    st.markdown("### 🔄 Calculadora Recovery Posición")
    st.caption(
        f"Para una posición con una pérdida latente total en dólares: introduce el "
        f"ticker y la pérdida en positivo (por ejemplo, 38). "
        f"**Con 'Shares' marcado** (tienes las 100 acciones): tu coste base efectivo "
        f"es precio en vivo + pérdida/100, y se buscan las covered calls ATM e ITM que "
        f"recuperan esa pérdida (el ITM exigiendo ${RECOVERY_MIN_MARGIN:.0f} de margen). "
        f"**Sin 'Shares'** (no tienes acciones): se buscan cash secured puts ATM/OTM "
        f"cuya prima recupere la pérdida (neto = prima×100 − pérdida, OTM con "
        f"${RECOVERY_MIN_MARGIN:.0f} de margen). Vencimiento a un máximo de "
        f"{RECOVERY_MAX_DTE} días. Sin comisión. Mismo formato de tabla comparativa "
        f"que la calculadora de asignación."
    )

    pc1, pc2, pc3, pc4 = st.columns([2, 1.5, 0.8, 1])
    with pc1:
        position_ticker_raw = st.text_input("Ticker", value="", placeholder="AAPL", key="position_ticker_input")
    with pc2:
        position_loss_total = st.number_input(
            "Pérdida latente total ($, en positivo)", min_value=0.01, max_value=1000000.0,
            value=38.0, step=1.0, key="position_loss_total",
            help="Pérdida TOTAL de la posición (1 contrato = 100 acciones), no por "
                 "acción. Ejemplo: 38 equivale a 0,38 $ por acción.",
        )
    with pc3:
        st.markdown("&nbsp;")
        position_has_shares = st.checkbox(
            "Shares", value=True, key="position_has_shares",
            help="Marcado: tengo las acciones → covered calls ATM/ITM. Desmarcado: "
                 "no tengo acciones → cash secured puts ATM/OTM cuya prima recupere "
                 "la pérdida.",
        )
    with pc4:
        st.markdown("&nbsp;")
        position_btn = st.button("🔄 Buscar Recovery", use_container_width=True, key="position_btn")

    if position_btn:
        position_ticker = _clean_ticker(position_ticker_raw)
        if not position_ticker:
            st.error("⚠️ Escribe un ticker válido.")
        else:
            with st.spinner(f"Buscando recovery para {position_ticker}..."):
                st.session_state["recovery_position_result"] = build_recovery_position_calculator(
                    position_ticker, position_loss_total, has_shares=position_has_shares,
                )

    pr = st.session_state.get("recovery_position_result")
    if pr:
        pr_is_put = pr.get("mode") == "put"
        st.markdown(
            f"#### 📄 {pr['ticker']} · "
            f"{'Cash Secured Put (sin acciones)' if pr_is_put else 'Covered Call (con acciones)'}"
        )
        if pr.get("error"):
            st.warning(f"⚠️ {pr['error']}")
        elif pr.get("current_price") is not None:
            if pr_is_put:
                p1, p2 = st.columns(2)
                p1.metric("💲 Precio en vivo", f"${pr['current_price']:.2f}")
                p2.metric("📉 Pérdida a recuperar", f"${pr['loss_dollar']:.2f}",
                          help="Se recupera solo con la prima del put: neto = prima×100 − pérdida.")
            else:
                p1, p2, p3 = st.columns(3)
                p1.metric("💲 Precio en vivo", f"${pr['current_price']:.2f}")
                p2.metric(
                    "📐 Coste base efectivo", f"${pr['effective_cost_basis']:.2f}",
                    help=(
                        f"= Precio en vivo (${pr['current_price']:.2f}) + pérdida total "
                        f"(${pr['loss_dollar']:.2f}) / 100."
                    ),
                )
                p3.metric("📉 Pérdida no realizada", f"${pr['loss_dollar']:.2f}",
                          delta=f"-{pr['loss_per_share']:.2f}/acción", delta_color="inverse")

            render_recovery_options(pr)

def render_results():
    """Renderiza los resultados guardados en session_state (filtros
    post-escaneo, métricas, tabs de ranking/detalle/gráficos). Hay VARIAS
    filas por ticker (una por strike)."""
    st.markdown("### 📊 Resultados")

    if "results" not in st.session_state or st.session_state["results"].empty:
        st.info("👆 Configura los parámetros y pulsa **INICIAR ESCANEO**.")
        return

    df_all = st.session_state["results"].copy()
    ts = st.session_state["scan_ts"]

    # Compatibilidad: resultados de un escaneo anterior a esta versión no
    # traen la columna Skew25.
    if "Skew25" not in df_all.columns:
        df_all["Skew25"] = np.nan

    st.markdown("#### 🔧 Filtros adicionales sobre resultados")
    st.caption("Se aplican sobre los strikes ya encontrados — no relanzan la descarga de datos.")
    colrf1, colrf2, colrf3, colrf4, colrf5 = st.columns(5)
    with colrf1:
        use_min_otm_filter = st.checkbox("Distancia OTM mínima (%)", value=True)
        min_otm_value = st.number_input("Valor mínimo (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5,
                                         disabled=not use_min_otm_filter, key="min_otm_value")
    with colrf2:
        use_max_delta_filter = st.checkbox("|Delta| máximo", value=True)
        max_delta_value = st.number_input("Valor máximo", min_value=0.0, max_value=1.0, value=0.20, step=0.01,
                                           disabled=not use_max_delta_filter, key="max_delta_value",
                                           help="Filas sin delta calculable se excluyen al activar este filtro.")
    with colrf3:
        use_min_oi_post_filter = st.checkbox("OI mínimo", value=True)
        min_oi_post_value = st.number_input("Valor mínimo", min_value=0, max_value=100000, value=50, step=10,
                                             disabled=not use_min_oi_post_filter, key="min_oi_post_value")
    with colrf4:
        use_min_vol_post_filter = st.checkbox("Volumen mínimo", value=False)
        min_vol_post_value = st.number_input("Valor mínimo", min_value=0, max_value=100000, value=10, step=10,
                                              disabled=not use_min_vol_post_filter, key="min_vol_post_value")
    with colrf5:
        use_skew_filter = st.checkbox(
            "Excluir skew25 alto", value=False,
            help="OFF por defecto: Skew25 es informativo. Activado: excluye los "
                 "tickers del X% de skew25 más alto de este escaneo (percentil "
                 "calculado sobre tickers distintos, no sobre filas). Skew25 = IV "
                 f"put 25δ − IV call 25δ, en puntos. Solo se aplica con al menos "
                 f"{SKEW_MIN_TICKERS} tickers con skew calculable; los tickers sin "
                 "skew calculable no se excluyen.",
        )
        skew_top_pct = st.number_input("Top X% a excluir", min_value=5, max_value=50, value=20, step=5,
                                        disabled=not use_skew_filter, key="skew_top_pct")

    df = df_all.copy()
    if use_min_otm_filter:
        df = df[df["OTM_%"] >= min_otm_value]
    if use_max_delta_filter:
        df = df[df["Delta"].notna() & (df["Delta"].abs() <= max_delta_value)]
    if use_min_oi_post_filter:
        df = df[df["OI"] >= min_oi_post_value]
    if use_min_vol_post_filter:
        df = df[df["Volumen"] >= min_vol_post_value]

    skew_applied = False
    skew_msg = None
    if use_skew_filter:
        # Percentil sobre TICKERS distintos del escaneo completo (df_all),
        # para que el corte no dependa de los demás filtros de esta fila.
        per_ticker = df_all.groupby("Ticker")["Skew25"].first().dropna()
        if len(per_ticker) < SKEW_MIN_TICKERS:
            skew_msg = (
                f"ℹ️ Filtro de skew NO aplicado: solo hay {len(per_ticker)} tickers con "
                f"skew calculable (mínimo {SKEW_MIN_TICKERS}) y con tan pocos el "
                f"percentil no es significativo."
            )
        else:
            cutoff = float(per_ticker.quantile(1 - skew_top_pct / 100))
            excluded = set(per_ticker[per_ticker >= cutoff].index)
            df = df[~df["Ticker"].isin(excluded)]
            skew_applied = True
            skew_msg = (
                f"ℹ️ Skew25: excluidos **{len(excluded)}** de {len(per_ticker)} tickers "
                f"(skew25 ≥ {cutoff:.2f} puntos, top {int(skew_top_pct)}% del escaneo)."
            )

    if use_min_otm_filter or use_max_delta_filter or use_min_oi_post_filter or use_min_vol_post_filter or skew_applied:
        st.caption(f"ℹ️ Mostrando **{len(df)}** de {len(df_all)} strikes tras aplicar estos filtros.")
    if skew_msg:
        st.caption(skew_msg)

    st.divider()

    if df.empty:
        st.warning("⚠️ Ningún strike del último escaneo cumple estos filtros adicionales. Ajusta los valores de arriba.")
        return

    # ── Orden de la tabla ──────────────────────────────────────────────
    sort_mode = st.radio(
        "Ordenar por",
        ["OTM_% (más seguro primero)", "Ticker, luego OTM_%", "Retorno_Capital_% (más prima primero)"],
        horizontal=True, key="sort_mode",
    )
    if sort_mode.startswith("OTM_%"):
        df = df.sort_values(["OTM_%", "Ticker"], ascending=[False, True])
    elif sort_mode.startswith("Ticker"):
        df = df.sort_values(["Ticker", "OTM_%"], ascending=[True, False])
    else:
        df = df.sort_values(["Retorno_Capital_%", "OTM_%"], ascending=[False, False])
    df = df.reset_index(drop=True)
    if "Rank" in df.columns:
        df = df.drop(columns=["Rank"])
    df.insert(0, "Rank", range(1, len(df) + 1))

    n_tickers = df["Ticker"].nunique()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📊 Strikes totales", len(df))
    k2.metric("🏷️ Tickers", n_tickers)
    k3.metric("🛡️ OTM máx.", f"{df['OTM_%'].max():.2f}%")
    k4.metric("💰 Retorno capital medio", f"{df['Retorno_Capital_%'].mean():.3f}%")
    k5.metric("🕐 Escaneo", ts.strftime("%H:%M:%S"))

    st.divider()

    tab1, tab2, tab3 = st.tabs(["📋 Ranking Completo", "🔍 Detalle", "📈 Gráficos"])

    with tab1:
        cols_show = [
            "Rank", "Ticker", "Precio", "Strike", "OTM_%", "Retorno_Capital_%",
            "Prima_Mid", "Bid", "Ask", "Capital_Requerido",
            "Delta", "DTE", "Vencimiento", "IV_%", "RV_%", "IV_RV", "Skew25",
            "OI", "Volumen", "Spread_%", "SMA30", "Dist_SMA30_%",
            "SMA200", "Dist_SMA200_%", "PCR",
        ]
        cols_show = [c for c in cols_show if c in df.columns]

        def color_otm(val):
            if val >= 15:
                return "background-color:#1e3a1e; color:#6daa45"
            if val >= 10:
                return "background-color:#3a3a1e; color:#e8af34"
            return ""

        def color_iv_rv(val):
            try:
                if val is None or pd.isna(val):
                    return ""
                if val >= 2.5:
                    return "background-color:#3a1e1e; color:#dd6974"
                if val >= 1.8:
                    return "background-color:#3a3a1e; color:#e8af34"
            except Exception:
                pass
            return ""

        styler = df[cols_show].style.map(color_otm, subset=["OTM_%"])
        if "IV_RV" in cols_show:
            styler = styler.map(color_iv_rv, subset=["IV_RV"])

        st.dataframe(styler, use_container_width=True, height=550)

        csv_export = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Descargar CSV", csv_export, f"csp_screener_{ts.strftime('%Y%m%d_%H%M')}.csv", "text/csv")

    with tab2:
        ticker_options = list(dict.fromkeys(df["Ticker"].tolist()))
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            selected = st.selectbox("Selecciona un ticker para ver el detalle", options=ticker_options, key="detail_ticker")
        row = None
        if selected:
            tdf = df[df["Ticker"] == selected].sort_values("OTM_%", ascending=False)
            strike_labels = {
                float(r["Strike"]): f"${r['Strike']:.2f} · {r['Retorno_Capital_%']:.2f}% · OTM {r['OTM_%']:.1f}%"
                for _, r in tdf.iterrows()
            }
            with dcol2:
                selected_strike = st.selectbox(
                    f"Strike ({len(tdf)} disponibles)",
                    options=list(strike_labels.keys()),
                    format_func=lambda k: strike_labels[k],
                    key=f"detail_strike_{selected}",
                )
            row = tdf[tdf["Strike"] == selected_strike].iloc[0]

        if row is not None:
            skew_txt = f"{row['Skew25']:.2f} pts" if pd.notna(row.get("Skew25")) else "n/d"
            st.markdown(f"## {selected} — Cash Secured Put (K ${row['Strike']})")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### 📌 Trade Setup")
                st.markdown(f"""
| Concepto | Valor |
|---|---|
| 💲 Precio subyacente | **${row['Precio']}** |
| 🎯 Strike | **${row['Strike']}** |
| 📅 Vencimiento | **{row['Vencimiento']}** (DTE: {row['DTE']}d) |
| 💵 Prima Mid | **${row['Prima_Mid']}** |
| 📊 Bid / Ask | ${row['Bid']} / ${row['Ask']} |
| 🛡️ Distancia OTM | **{row['OTM_%']}%** |
| 💰 Retorno sobre capital | {row['Retorno_Capital_%']}% |
| 📐 Delta | {row['Delta']} |
""")
            with col_b:
                st.markdown("### 📊 Contexto")
                st.markdown(f"""
| Concepto | Valor |
|---|---|
| 💵 Capital requerido (1 contrato) | **${row['Capital_Requerido']:,.2f}** |
| 📈 IV / RV | {row['IV_%']}% / {row['RV_%']}% (ratio: {row['IV_RV']}) |
| 📉 Skew25 (put 25δ − call 25δ) | {skew_txt} |
| 💧 OI / Volumen | {row['OI']:,} / {row['Volumen']:,} |
| 〰️ Spread bid-ask | {row['Spread_%']}% |
| 📐 SMA30 | {row['SMA30']} ({row['Dist_SMA30_%']}%) |
| 📐 SMA200 | {row['SMA200']} ({row['Dist_SMA200_%']}%) |
| 🗳️ PCR (informativo) | {row['PCR']} |
""")
            st.markdown("---")
            st.markdown("### 💡 Interpretación")
            otm = row["OTM_%"]
            if otm >= 15:
                st.success(f"🟢 **Margen de seguridad alto**: el precio puede caer un {otm:.1f}% antes de que el put entre ITM.")
            elif otm >= 8:
                st.warning(f"🟡 **Margen moderado**: {otm:.1f}% de distancia hasta el strike.")
            else:
                st.error(f"🔴 **Margen bajo**: solo {otm:.1f}% de distancia hasta el strike.")
            st.info(
                f"Vendiendo este put cobras **${row['Prima_Mid']}** por acción "
                f"(${row['Prima_Mid']*100:.2f} por contrato), reservando "
                f"**${row['Capital_Requerido']:,.2f}** en efectivo. Si el subyacente "
                f"cierra por encima del strike **${row['Strike']}** al vencimiento, "
                f"te quedas la prima íntegra sin que te asignen las acciones."
            )

    with tab3:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            ticker_chart = st.selectbox("Ver gráfico de precio", options=list(dict.fromkeys(df["Ticker"].tolist())),
                                         key="chart_select")
            chart_days = st.select_slider("Días visibles", options=[60, 90, 120, 180, 250, 400], value=120,
                                           key="chart_days")
            if ticker_chart:
                strikes_ticker = df[df["Ticker"] == ticker_chart]
                fig = plot_price(ticker_chart, strikes_df=strikes_ticker, days=chart_days)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(
                        f"Se dibujan los {len(strikes_ticker)} strikes de {ticker_chart} que siguen en la tabla "
                        f"(tras los filtros adicionales). Color: verde = más prima, ámbar = menos."
                    )
                else:
                    st.warning("No se pudo cargar el gráfico.")
        with col_g2:
            fig_scatter = px.scatter(
                df, x="Retorno_Capital_%", y="OTM_%", text="Strike", color="Ticker",
                title="Distancia OTM vs Prima% (un punto por strike)",
                template="plotly_dark", height=420,
                labels={"Retorno_Capital_%": "Retorno capital (%)", "OTM_%": "Distancia OTM (%)"},
                hover_data=["Ticker", "Strike", "Prima_Mid", "Delta"],
            )
            fig_scatter.update_traces(textposition="top center", marker_size=9)
            fig_scatter.update_layout(showlegend=n_tickers <= 15)
            st.plotly_chart(fig_scatter, use_container_width=True)

        best_per_ticker = (
            df.groupby("Ticker", as_index=False)
              .agg(OTM_max=("OTM_%", "max"), Strikes=("Strike", "count"))
              .sort_values("OTM_max", ascending=False)
              .head(20)
        )
        fig_bar = px.bar(
            best_per_ticker, x="Ticker", y="OTM_max", color="OTM_max", text="Strikes",
            color_continuous_scale=["#dd6974", "#e8af34", "#6daa45"],
            title="Top 20 tickers — mejor distancia OTM % (el número = strikes válidos del ticker)",
            template="plotly_dark", height=400,
            labels={"OTM_max": "Distancia OTM máx. (%)"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)


if __name__ == "__main__":
    main()
