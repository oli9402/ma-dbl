"""

Run from the repository root:
    python -m src.case_study.data.nachtigall_replication_data
"""


import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.filters.hp_filter import hpfilter

from src.path import DATA_CASE_STUDY
# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

YEARS = (2001, 2021)              # emission years used  in D'Arcangelo et al.
HP_LAMBDA = 100                   # HP Filter setting
EXCLUDED = ["PER", "ROU", "USA", "EU27_2020", "BRA"]  # EU aggregate, Peru and Romania excluded (missing data). Drownstream analysis led to exclusion of BRA since CAPMF was 0 --> led to same sample size as in Nachtigall
N_INSTRUMENTS = 56                # N CAPMF instruments. Used for aggreation into country level score


WB_DIR = DATA_CASE_STUDY / "01-WDI"
WB_FILE = WB_DIR / "wdi_wgi_raw.csv"
WB_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"

# indicator code for api use
WB_INDICATORS = {
    "NY.GDP.MKTP.PP.KD": (2, "gdp"),             # GDP, PPP, constant international $ (WDI now uses 2021 prices)
    "SP.POP.TOTL": (2, "pop"),                   # population, total
    "NE.IMP.GNFS.ZS": (2, "imports"),            # imports of goods and services, % of GDP
    "NV.SRV.TOTL.ZS": (2, "services"),           # services, value added, % of GDP
    "EG.EGY.PRIM.PP.KD": (2, "energy_intensity"),  # MJ per $ PPP GDP (mediator)
    "GOV_WGI_RL.EST": (3, "rule_of_law"),        # rule of law estimate (-2.5 to 2.5)
}


CAPMF_DIR = DATA_CASE_STUDY / "02-CAPMF"
CAPMF_FILE = CAPMF_DIR / "capmf.csv"

PRIMAP_DIR = DATA_CASE_STUDY / "03-PRIMAP"
PRIMAP_FILE = PRIMAP_DIR / "Guetschow-et-al-2023a-PRIMAP-hist_v2.4.2_final_09-Mar-2023.csv"




PANEL_FILE = DATA_CASE_STUDY / "nachtigall_panel.csv"


# ---------------------------------------------------------------------------
# World Bank Api Call
# ---------------------------------------------------------------------------



def _get_wb_indicator(indicator: str, source: int, countries: list[str], start: int, end: int) -> pd.DataFrame:
    """One World Bank API indicator for the given countries, long format (ISO, year, value)."""
    url = WB_URL.format(countries=";".join(countries), indicator=indicator)
    params = {"source": source, "format": "json", "date": f"{start}:{end}", "per_page": 20000}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    payload = r.json()
    meta = payload[0]
    rows = payload[1] if len(payload) > 1 else None
    if not rows:
        raise RuntimeError(f"World Bank API returned no data for {indicator}: {meta}")
    if meta.get("pages", 1) > 1:
        raise RuntimeError(f"{indicator}: more than one page returned, increase per_page")
    return pd.DataFrame(
        {"ISO": [x["countryiso3code"] for x in rows],
         "year": [int(x["date"]) for x in rows],
         "indicator": indicator,
         "value": [x["value"] for x in rows]}
    )


def download_world_bank(countries: list[str]) -> None:
    """Download all WDI and WGI indicators for the sample countries, 2001-2021."""

    start, end = YEARS[0], YEARS[1]
    frames = []
    for indicator, (source, _) in WB_INDICATORS.items():
        print(f"Downloading World Bank {indicator}")
        frames.append(_get_wb_indicator(indicator, source, countries, start, end))
    pd.concat(frames, ignore_index=True).to_csv(WB_FILE, index=False)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_capmf() -> pd.DataFrame:
    """
    Overall CAPMF stringency per REF_AREA (ISO) x TIME_PERIOD (year): avg. of insturment values
    i.e. the mean with missing scores set to zero (D'Arcangelo et al. 2024, Methods).
    """
    raw = pd.read_csv(CAPMF_FILE)
    raw = raw.drop(columns=raw.filter(like="Unnamed").columns)
    raw = raw.drop_duplicates(["REF_AREA", "TIME_PERIOD", "CLIM_ACT_POL"])
    raw = raw[raw["CLIM_ACT_POL"].str.startswith("LEV3_")]    
    n = raw.groupby(["REF_AREA", "TIME_PERIOD"])["CLIM_ACT_POL"].nunique()
    if not (n == N_INSTRUMENTS).all():
        raise ValueError(f"expected {N_INSTRUMENTS} instruments per country-year, got {sorted(n.unique())}")

    capmf = (
        raw.assign(value=raw["OBS_VALUE"].fillna(0))
        .groupby(["REF_AREA", "TIME_PERIOD"], as_index=False)["value"].sum()
    )
    capmf["capmf_raw"] = capmf.pop("value") / N_INSTRUMENTS
    capmf = capmf.rename(columns = {"REF_AREA": "ISO",
                                    "TIME_PERIOD" : "year"})
    return capmf


def load_primap(countries: list[str]) -> pd.DataFrame:
    """GHG and CO2 emissions excl. LULUCF in kt, ISO x year."""
    df = pd.read_csv(PRIMAP_FILE)
    entities = {"KYOTOGHG (AR4GWP100)": "ghg", "CO2": "co2"}
    df = df[
        (df["scenario (PRIMAP-hist)"] == "HISTCR")
        & (df["category (IPCC2006_PRIMAP)"] == "M.0.EL")
        & (df["entity"].isin(entities))
        & (df["area (ISO3)"].isin(countries))
    ]
    year_cols = [str(y) for y in range(YEARS[0], YEARS[1] + 1)]
    long = df.melt(id_vars=["area (ISO3)", "entity"], value_vars=year_cols, var_name="year", value_name="kt")
    wide = long.pivot_table(index=["area (ISO3)", "year"], columns="entity", values="kt").rename(columns=entities)
    wide = wide.reset_index().rename(columns={"area (ISO3)": "ISO"})
    wide["year"] = wide["year"].astype(int)
    return wide[["ISO", "year", "ghg", "co2"]]


def load_world_bank() -> pd.DataFrame:
    """WDI and WGI indicators in wide format, ISO x year; rule of law interpolated within country."""
    raw = pd.read_csv(WB_FILE)
    names = {code: name for code, (_, name) in WB_INDICATORS.items()}
    wide = raw.pivot_table(index=["ISO", "year"], columns="indicator", values="value").rename(columns=names)
    wide = wide.reset_index().sort_values(["ISO", "year"])
    # WGI were published biennially before 2002 (1996, 1998, 2000): fill 1997, 1999, 2001 linearly
    wide["rule_of_law"] = wide.groupby("ISO")["rule_of_law"].transform(
        lambda s: s.interpolate(method="linear", limit_area="inside")
    )
    return wide


def _hp_cycle(log_gdp: pd.Series) -> pd.Series:
    """Cyclical component of log GDP from the HP filter (one country, sorted by year)."""
    s = log_gdp.dropna()
    if len(s) < 4:
        return pd.Series(np.nan, index=log_gdp.index)
    cycle, _ = hpfilter(s, lamb=HP_LAMBDA)
    return cycle.reindex(log_gdp.index)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def build_panel() -> pd.DataFrame:
    """
    Country x year panel, 48 countries, 2001-2021.

    Columns:
        ISO, year
        log_ghg, log_co2                    outcomes (log kt)
        capmf_raw                           overall stringency in t (0-10)
        capmf_lag_raw                       stringency in t-1 (0-10)
        capmf_lag                           stringency in t-1, standardised (mean 0, SD 1)
        log_gdp, log_gdp_sq, hp_cycle,
        log_pop, imports, services,
        rule_of_law                         controls
        log_energy_intensity                mediator
        complete                            all variables of the main specification observed
    """
    capmf = load_capmf()
    countries = sorted(set(capmf["ISO"]) - set(EXCLUDED))


    # treatment: lag within country, before restricting the years
    capmf = capmf[capmf["ISO"].isin(countries)].sort_values(["ISO", "year"])
    capmf["capmf_lag_raw"] = capmf.groupby("ISO")["capmf_raw"].shift(1)

    # controls: logs and HP filter on the longer window
    wb = load_world_bank()
    wb = wb[wb["ISO"].isin(countries)]
    wb["log_gdp"] = np.log(wb["gdp"])
    wb["log_gdp_sq"] = wb["log_gdp"] ** 2
    wb["log_pop"] = np.log(wb["pop"])
    wb["log_energy_intensity"] = np.log(wb["energy_intensity"])
    hp_window = wb["year"].between(*YEARS)
    wb.loc[hp_window, "hp_cycle"] = (
        wb[hp_window].sort_values(["ISO", "year"]).groupby("ISO")["log_gdp"].transform(_hp_cycle)
    )

    emissions = load_primap(countries)
    emissions["log_ghg"] = np.log(emissions["ghg"])
    emissions["log_co2"] = np.log(emissions["co2"])

    # balanced country x year frame, then merge
    frame = pd.MultiIndex.from_product(
        [countries, range(YEARS[0], YEARS[1] + 1)], names=["ISO", "year"]
    ).to_frame(index=False)
    panel = (
        frame.merge(emissions, on=["ISO", "year"], how="left")
        .merge(capmf[["ISO", "year", "capmf_raw", "capmf_lag_raw"]], on=["ISO", "year"], how="left")
        .merge(wb, on=["ISO", "year"], how="left")
    )

    main_vars = ["log_ghg", "capmf_lag_raw", "log_gdp", "log_gdp_sq", "hp_cycle",
                 "log_pop", "imports", "services", "rule_of_law"]
    panel["complete"] = panel[main_vars].notna().all(axis=1)


    s = panel.loc[panel["complete"], "capmf_lag_raw"]
    panel["capmf_lag"] = (panel["capmf_lag_raw"] - s.mean()) / s.std()
    print(f"CAPMF (lag) standardised: mean {s.mean():.3f}, SD {s.std():.3f}")

    cols = ["ISO", "year", "log_ghg", "log_co2", "capmf_raw", "capmf_lag_raw", "capmf_lag",
            "log_gdp", "log_gdp_sq", "hp_cycle", "log_pop", "imports", "services", "rule_of_law",
            "log_energy_intensity", "ghg", "co2", "gdp", "pop", "energy_intensity", "complete"]
    return panel[cols].sort_values(["ISO", "year"]).reset_index(drop=True)


def load_panel() -> pd.DataFrame:
    """Load the saved panel (build it first with this script)."""
    return pd.read_csv(PANEL_FILE)


def summarise(panel: pd.DataFrame) -> None:
    n_complete = panel["complete"].sum()
    print(f"\nPanel: {panel['ISO'].nunique()} countries, {panel['year'].min()}-{panel['year'].max()}, "
          f"{len(panel)} rows, {n_complete} complete (original study: 993)")
    missing = panel.drop(columns="complete").isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        print("\nMissing values per column:")
        print(missing.to_string())
        incomplete = panel.loc[~panel["complete"]].groupby("ISO")["year"].agg(["count", "min", "max"])
        print("\nIncomplete country-years (main specification):")
        print(incomplete.to_string())

def main() -> None:
   
    panel = build_panel()
    PANEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_FILE, index=False)
    summarise(panel)
    print(f"\nSaved -> {PANEL_FILE}")


if __name__ == "__main__":
    main()
