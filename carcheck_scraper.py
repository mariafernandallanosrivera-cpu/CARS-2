#!/usr/bin/env python3
"""Production scraper for vehicle data from https://www.carcheck.co.uk/.

Features
--------
- Accepts registrations from an in-code list or CSV input.
- Uses Playwright for robust dynamic-page navigation.
- Uses BeautifulSoup for resilient HTML parsing.
- Applies strict field mapping and normalization rules.
- Performs deterministic inference for vehicle origin/type only.
- Never fabricates unavailable values (blank output policy).
- Exports:
  1) Main CSV with exact required columns/order
  2) Missing-field/status summary CSV
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from bs4 import BeautifulSoup
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)

BASE_URL = "https://www.carcheck.co.uk/"

FINAL_COLUMNS: List[str] = [
    "Registration",
    "Car Brand",
    "Model",
    "Make",
    "Car Colour",
    "Vehicle Type",
    "Vehicle Origin",
    "Manufacturer year",
    "First Registration",
    "Fuel Type",
    "engine_size_cc",
    "co2_emission_gkm",
    "Tax",
    "Expiry of Tax",
    "MOT",
    "Expiry of MOT",
    "Mileage",
    "Per Gallon",
    "Annual Tax",
]

# Deterministic manufacturer-country mapping.
BRAND_ORIGIN_MAP: Dict[str, str] = {
    "ALFA ROMEO": "Italy",
    "AUDI": "Germany",
    "BMW": "Germany",
    "CITROEN": "France",
    "DACIA": "Romania",
    "FIAT": "Italy",
    "FORD": "USA",
    "HONDA": "Japan",
    "HYUNDAI": "South Korea",
    "JAGUAR": "United Kingdom",
    "JEEP": "USA",
    "KIA": "South Korea",
    "LAND ROVER": "United Kingdom",
    "LEXUS": "Japan",
    "MAZDA": "Japan",
    "MERCEDES": "Germany",
    "MERCEDES-BENZ": "Germany",
    "MG": "United Kingdom",
    "MINI": "United Kingdom",
    "MITSUBISHI": "Japan",
    "NISSAN": "Japan",
    "PEUGEOT": "France",
    "PORSCHE": "Germany",
    "RENAULT": "France",
    "SEAT": "Spain",
    "SKODA": "Czech Republic",
    "SUZUKI": "Japan",
    "TESLA": "USA",
    "TOYOTA": "Japan",
    "VAUXHALL": "United Kingdom",
    "VOLKSWAGEN": "Germany",
    "VW": "Germany",
    "VOLVO": "Sweden",
}

# Controlled, conservative make/model -> vehicle type rules.
VEHICLE_TYPE_RULES: Dict[str, List[Tuple[re.Pattern[str], str]]] = {
    "BMW": [
        (re.compile(r"\bX[1-7]\b", re.I), "SUV"),
        (re.compile(r"\b[1-8]\s*SERIES\b", re.I), "Sedan"),
        (re.compile(r"\bTOURING\b", re.I), "Estate"),
    ],
    "FORD": [
        (re.compile(r"\bFIESTA\b|\bFOCUS\b", re.I), "Hatchback"),
        (re.compile(r"\bKUGA\b|\bPUMA\b|\bECOSPORT\b", re.I), "SUV"),
        (re.compile(r"\bTRANSIT\b", re.I), "Van"),
        (re.compile(r"\bRANGER\b", re.I), "Pickup"),
    ],
    "HONDA": [
        (re.compile(r"\bCIVIC\b|\bJAZZ\b", re.I), "Hatchback"),
        (re.compile(r"\bCR-V\b|\bHR-V\b", re.I), "SUV"),
    ],
    "TOYOTA": [
        (re.compile(r"\bYARIS\b|\bAURIS\b|\bCOROLLA\b", re.I), "Hatchback"),
        (re.compile(r"\bRAV4\b|\bC-HR\b", re.I), "SUV"),
        (re.compile(r"\bHILUX\b", re.I), "Pickup"),
    ],
    "VOLKSWAGEN": [
        (re.compile(r"\bGOLF\b|\bPOLO\b|\bUP!?\b", re.I), "Hatchback"),
        (re.compile(r"\bPASSAT\b", re.I), "Sedan"),
        (re.compile(r"\bTIGUAN\b|\bTOUAREG\b|\bT-ROC\b", re.I), "SUV"),
        (re.compile(r"\bTRANSPORTER\b|\bCADDY\b", re.I), "Van"),
    ],
}


@dataclass
class VehicleRecord:
    """Represents one final output row."""

    Registration: str = ""
    Car_Brand: str = ""
    Model: str = ""
    Make: str = ""
    Car_Colour: str = ""
    Vehicle_Type: str = ""
    Vehicle_Origin: str = ""
    Manufacturer_year: str = ""
    First_Registration: str = ""
    Fuel_Type: str = ""
    engine_size_cc: Optional[int] = None
    co2_emission_gkm: Optional[int] = None
    Tax: Optional[float] = None
    Expiry_of_Tax: str = ""
    MOT: str = ""
    Expiry_of_MOT: str = ""
    Mileage: Optional[int] = None
    Per_Gallon: Optional[float] = None
    Annual_Tax: Optional[float] = None

    def to_csv_row(self) -> Dict[str, Any]:
        """Return exact output schema with blank-string null policy."""
        return {
            "Registration": self.Registration,
            "Car Brand": self.Car_Brand,
            "Model": self.Model,
            "Make": self.Make,
            "Car Colour": self.Car_Colour,
            "Vehicle Type": self.Vehicle_Type,
            "Vehicle Origin": self.Vehicle_Origin,
            "Manufacturer year": self.Manufacturer_year,
            "First Registration": self.First_Registration,
            "Fuel Type": self.Fuel_Type,
            "engine_size_cc": "" if self.engine_size_cc is None else int(self.engine_size_cc),
            "co2_emission_gkm": "" if self.co2_emission_gkm is None else int(self.co2_emission_gkm),
            "Tax": "" if self.Tax is None else self.Tax,
            "Expiry of Tax": self.Expiry_of_Tax,
            "MOT": self.MOT,
            "Expiry of MOT": self.Expiry_of_MOT,
            "Mileage": "" if self.Mileage is None else int(self.Mileage),
            "Per Gallon": "" if self.Per_Gallon is None else self.Per_Gallon,
            "Annual Tax": "" if self.Annual_Tax is None else self.Annual_Tax,
        }


def setup_logging(log_file: Optional[Path], verbose: bool) -> None:
    """Configure console + optional file logging."""
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=handlers,
    )


def normalize_registration(reg: str) -> str:
    """Normalize registration: uppercase and remove spaces."""
    return re.sub(r"\s+", "", (reg or "").strip().upper())


def normalize_text(value: str) -> str:
    """Normalize text whitespace and trim."""
    return re.sub(r"\s+", " ", (value or "")).strip()


def canonical_label(label: str) -> str:
    """Normalize labels for matching across small site variations."""
    s = normalize_text(label).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def first_non_empty(values: Sequence[str]) -> str:
    """Return first non-empty normalized value."""
    for value in values:
        cleaned = normalize_text(value)
        if cleaned:
            return cleaned
    return ""


def parse_int_like(value: str) -> Optional[int]:
    """Parse integer from values such as '1.318 cc', '39.421 mi', '114 g/km'."""
    digits = re.sub(r"[^\d]", "", value or "")
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def parse_float_like(value: str) -> Optional[float]:
    """Parse float from values such as '57.6 mpg'."""
    m = re.search(r"\d+(?:[\.,]\d+)?", value or "")
    if not m:
        return None
    number_text = m.group(0).replace(",", ".")
    try:
        return float(number_text)
    except ValueError:
        return None


def parse_currency_pounds(value: str) -> Optional[float]:
    """Parse annual tax pounds from strings such as '£ 35,00,-' or '£180'."""
    if not value:
        return None

    cleaned = value.replace(" ", "")
    m = re.search(r"£?([\d.,]+)", cleaned)
    if not m:
        return None

    token = m.group(1)
    if "," in token and "." not in token:
        parts = token.split(",")
        if len(parts[-1]) in (1, 2):
            token = "".join(parts[:-1]) or parts[0]
        else:
            token = "".join(parts)
    else:
        token = token.replace(",", "")

    try:
        return float(int(float(token)))
    except ValueError:
        return None


def parse_date_for_sorting(value: str) -> Optional[datetime]:
    """Parse common date strings for sorting mileage rows."""
    text = normalize_text(value)
    patterns = ["%d %B %Y", "%d %b %Y", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"]
    for pattern in patterns:
        try:
            return datetime.strptime(text, pattern)
        except ValueError:
            continue
    return None


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    """De-duplicate values while preserving order."""
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_registrations_from_csv(path: Path, column: Optional[str]) -> List[str]:
    """Load registrations from CSV using column name or first column."""
    regs: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return regs

        target_col = column if column in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            reg = normalize_registration(row.get(target_col, ""))
            if reg:
                regs.append(reg)
    return regs


def build_kv_map(soup: BeautifulSoup) -> Dict[str, str]:
    """Build key/value map from multiple HTML structures."""
    kv: Dict[str, str] = {}

    # 1) table rows
    for tr in soup.select("tr"):
        ths = [normalize_text(th.get_text(" ", strip=True)) for th in tr.select("th")]
        tds = [normalize_text(td.get_text(" ", strip=True)) for td in tr.select("td")]
        if ths and tds:
            key = canonical_label(ths[0])
            value = normalize_text(" ".join(tds))
            if key and value:
                kv.setdefault(key, value)

    # 2) definition lists
    for dl in soup.select("dl"):
        dts = dl.select("dt")
        dds = dl.select("dd")
        for dt, dd in zip(dts, dds):
            key = canonical_label(dt.get_text(" ", strip=True))
            value = normalize_text(dd.get_text(" ", strip=True))
            if key and value:
                kv.setdefault(key, value)

    # 3) generic "Label: Value" texts
    for node in soup.select("li, p, div, span"):
        text = normalize_text(node.get_text(" ", strip=True))
        if ":" not in text or len(text) > 220:
            continue
        left, right = text.split(":", 1)
        key = canonical_label(left)
        value = normalize_text(right)
        if key and value and len(key.split()) <= 8:
            kv.setdefault(key, value)

    return kv


def kv_get(kv: Dict[str, str], labels: Sequence[str]) -> str:
    """Get first matched value from canonical-label candidates."""
    for label in labels:
        key = canonical_label(label)
        if key in kv:
            return kv[key]
    return ""


def extract_registration(soup: BeautifulSoup, fallback: str) -> str:
    """Extract registration from likely plate/header areas."""
    patterns = [
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z]{3}\b"),
        re.compile(r"\b[A-Z]{1,3}\d{1,4}[A-Z]{1,3}\b"),
    ]

    texts: List[str] = []
    for selector in ("h1", "h2", ".plate", "[class*='plate']", "[id*='plate']"):
        for node in soup.select(selector):
            texts.append(normalize_text(node.get_text(" ", strip=True)).upper())

    texts.append(normalize_text(soup.get_text(" ", strip=True)).upper())

    for text in texts:
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return normalize_registration(match.group(0))

    return normalize_registration(fallback)


def parse_latest_visible_mileage(soup: BeautifulSoup) -> Optional[int]:
    """Extract mileage from visible history rows and select latest readable date."""
    candidates: List[Tuple[Optional[datetime], int]] = []

    for tr in soup.select("tr"):
        row_text = normalize_text(tr.get_text(" ", strip=True))
        if "mi" not in row_text.lower() and "mileage" not in row_text.lower():
            continue

        # Skip likely hidden/blurred rows if obvious class markers exist
        class_text = " ".join(tr.get("class", [])) if tr.has_attr("class") else ""
        if re.search(r"blur|hidden|locked", class_text, re.I):
            continue

        cells = [normalize_text(td.get_text(" ", strip=True)) for td in tr.select("td")]
        joined = " | ".join(cells) if cells else row_text

        miles_match = re.search(r"([\d\.,\s]+)\s*mi\b", joined, re.I)
        if not miles_match:
            continue

        miles = parse_int_like(miles_match.group(1))
        if miles is None:
            continue

        date_match = re.search(
            r"(\d{1,2}\s+[A-Za-z]+\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
            joined,
        )
        dt = parse_date_for_sorting(date_match.group(1)) if date_match else None

        candidates.append((dt, miles))

    if not candidates:
        return None

    dated = [item for item in candidates if item[0] is not None]
    if dated:
        dated.sort(key=lambda x: x[0])
        return dated[-1][1]

    return candidates[-1][1]


def infer_vehicle_origin(make: str) -> str:
    """Infer vehicle origin by deterministic make mapping."""
    return BRAND_ORIGIN_MAP.get(make.strip().upper(), "") if make else ""


def infer_vehicle_type(make: str, model: str) -> str:
    """Infer vehicle type using controlled make/model rules only."""
    if not make or not model:
        return ""
    rules = VEHICLE_TYPE_RULES.get(make.strip().upper(), [])
    for pattern, vehicle_type in rules:
        if pattern.search(model):
            return vehicle_type
    return ""


def polite_delay(min_seconds: float = 1.2, max_seconds: float = 2.2) -> None:
    """Randomized delay between requests."""
    time.sleep(random.uniform(min_seconds, max_seconds))


class CarCheckScraper:
    """Scraper orchestration for carcheck.co.uk pages."""

    def __init__(
        self,
        timeout_ms: int = 45000,
        retries: int = 2,
        headless: bool = True,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.retries = retries
        self.headless = headless
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None

    def __enter__(self) -> "CarCheckScraper":
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def scrape_registration(self, registration: str) -> Tuple[VehicleRecord, List[str], str]:
        """Scrape one registration with retry behavior."""
        record = VehicleRecord(Registration=registration)
        last_error = ""

        for attempt in range(1, self.retries + 2):
            context: Optional[BrowserContext] = None
            page: Optional[Page] = None
            try:
                if not self._browser:
                    raise RuntimeError("Browser is not initialized")

                context = self._browser.new_context()
                page = context.new_page()
                page.set_default_timeout(self.timeout_ms)

                html = self._load_vehicle_page_html(page, registration)
                if not html:
                    raise RuntimeError("Empty HTML content")

                record = self._parse_vehicle_page(html, registration)
                missing = self._missing_fields(record)
                return record, missing, "success"

            except Exception as exc:
                last_error = str(exc)
                logging.warning("%s | attempt %d failed: %s", registration, attempt, exc)
                polite_delay(0.8, 1.5)
            finally:
                if context:
                    context.close()

        logging.error("%s | failed after retries: %s", registration, last_error)
        return record, self._missing_fields(record), f"error: {last_error}"

    def _load_vehicle_page_html(self, page: Page, registration: str) -> str:
        """Navigate via search flow; fallback to deterministic URL probes."""
        page.goto(BASE_URL, wait_until="domcontentloaded", timeout=self.timeout_ms)

        # Optional consent/cookie clicks (safe no-op if not present)
        for consent_selector in [
            "button:has-text('Accept')",
            "button:has-text('I Agree')",
            "button:has-text('Allow all')",
        ]:
            try:
                page.locator(consent_selector).first.click(timeout=1200)
                break
            except Exception:
                continue

        search_success = self._try_site_search(page, registration)

        if not search_success:
            for url in self._candidate_urls(registration):
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
                    if self._looks_like_result_page(page, registration):
                        break
                except PlaywrightTimeoutError:
                    continue

        polite_delay()
        return page.content()

    def _try_site_search(self, page: Page, registration: str) -> bool:
        """Try to submit the registration from the homepage search box."""
        input_selectors = [
            "input[name*='reg']",
            "input[id*='reg']",
            "input[placeholder*='registration' i]",
            "input[placeholder*='reg' i]",
            "form input[type='text']",
        ]

        button_selectors = [
            "button[type='submit']",
            "button:has-text('Check')",
            "button:has-text('Search')",
            "input[type='submit']",
        ]

        for selector in input_selectors:
            field = page.locator(selector).first
            try:
                if field.count() == 0:
                    continue
                field.click(timeout=1500)
                field.fill(registration)

                submitted = False
                for bsel in button_selectors:
                    btn = page.locator(bsel).first
                    if btn.count() > 0:
                        try:
                            btn.click(timeout=1500)
                            submitted = True
                            break
                        except Exception:
                            continue

                if not submitted:
                    field.press("Enter")

                page.wait_for_load_state("domcontentloaded", timeout=self.timeout_ms)
                if self._looks_like_result_page(page, registration):
                    return True
            except Exception:
                continue

        return False

    @staticmethod
    def _candidate_urls(registration: str) -> List[str]:
        """Build deterministic fallback URLs."""
        base = BASE_URL.rstrip("/")
        return [
            f"{base}/{registration}",
            f"{base}/check/{registration}",
            f"{base}/free-car-check/{registration}",
            f"{base}/?vrm={registration}",
            f"{base}/?reg={registration}",
        ]

    @staticmethod
    def _looks_like_result_page(page: Page, registration: str) -> bool:
        """Heuristic check whether current page is likely a vehicle result page."""
        text = normalize_text(page.content()).upper()
        if registration.upper() in text:
            return True
        signals = ["YEAR OF MANUFACTURE", "ENGINE CAPACITY", "CO2", "MOT", "TAX"]
        return sum(1 for s in signals if s in text) >= 2

    def _parse_vehicle_page(self, html: str, registration: str) -> VehicleRecord:
        """Parse HTML and map required fields with strict quality policy."""
        soup = BeautifulSoup(html, "lxml")
        kv = build_kv_map(soup)

        reg = extract_registration(soup, registration)
        make = first_non_empty([kv_get(kv, ["Make"])])
        model = first_non_empty([kv_get(kv, ["Model"])])
        colour = first_non_empty([kv_get(kv, ["Colour", "Color"])])
        manufacturer_year = first_non_empty([kv_get(kv, ["Year of manufacture", "Manufactured"])])
        first_registration = first_non_empty([kv_get(kv, ["First mileage registration", "First registration"])])
        fuel_type = first_non_empty([kv_get(kv, ["Fuel type", "Fuel"])])

        engine_cc = parse_int_like(kv_get(kv, ["Engine capacity", "Engine size"]))
        co2 = parse_int_like(kv_get(kv, ["CO2 emission", "CO2 emissions"]))
        per_gallon = parse_float_like(kv_get(kv, ["Consumption combined", "Combined consumption"]))

        annual_tax = parse_currency_pounds(
            kv_get(kv, ["Single payment (12 months)", "Single payment 12 months", "12 months"])
        )

        expiry_tax = first_non_empty([kv_get(kv, ["Tax due", "Tax expiry"])])

        mot_raw = first_non_empty([kv_get(kv, ["MOT status", "MOT"])])
        expiry_mot = first_non_empty([kv_get(kv, ["MOT expiry", "MOT due"])])

        mot = ""
        if mot_raw:
            low = mot_raw.lower()
            if any(token in low for token in ["valid", "active", "pass"]):
                mot = "Valid"

        mileage = parse_latest_visible_mileage(soup)

        vehicle_origin = infer_vehicle_origin(make)
        vehicle_type = infer_vehicle_type(make, model)

        return VehicleRecord(
            Registration=normalize_registration(reg),
            Car_Brand=normalize_text(make),
            Model=normalize_text(model),
            Make=normalize_text(make),
            Car_Colour=normalize_text(colour),
            Vehicle_Type=vehicle_type,
            Vehicle_Origin=vehicle_origin,
            Manufacturer_year=normalize_text(manufacturer_year),
            First_Registration=normalize_text(first_registration),
            Fuel_Type=normalize_text(fuel_type),
            engine_size_cc=engine_cc,
            co2_emission_gkm=co2,
            Tax=annual_tax,
            Expiry_of_Tax=normalize_text(expiry_tax),
            MOT=mot,
            Expiry_of_MOT=normalize_text(expiry_mot),
            Mileage=mileage,
            Per_Gallon=per_gallon,
            Annual_Tax=annual_tax,
        )

    @staticmethod
    def _missing_fields(record: VehicleRecord) -> List[str]:
        """List missing required fields for diagnostics."""
        row = record.to_csv_row()
        return [column for column in FINAL_COLUMNS if row.get(column, "") == ""]


def build_dataframe(records: Sequence[VehicleRecord]) -> pd.DataFrame:
    """Build final dataframe with exact column order."""
    rows = [record.to_csv_row() for record in records]
    return pd.DataFrame(rows, columns=FINAL_COLUMNS)


def write_missing_summary(output_path: Path, items: Sequence[Dict[str, Any]]) -> None:
    """Write scrape status and missing field diagnostics."""
    if not items:
        return
    pd.DataFrame(items).to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Scrape carcheck.co.uk vehicle data")
    parser.add_argument("--input-csv", type=Path, default=None, help="CSV with one registration per row")
    parser.add_argument("--input-column", type=str, default=None, help="Column name containing registrations")
    parser.add_argument("--output-csv", type=Path, default=Path("vehicle_output.csv"), help="Main CSV output path")
    parser.add_argument(
        "--missing-csv",
        type=Path,
        default=Path("vehicle_missing_summary.csv"),
        help="Missing/status summary CSV output path",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="Optional log file path")
    parser.add_argument("--headful", action="store_true", help="Run browser in visible mode")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args()


def run(registrations: Sequence[str], args: argparse.Namespace) -> None:
    """Execute the scraping pipeline."""
    registrations = dedupe_keep_order(normalize_registration(r) for r in registrations if r)
    if not registrations:
        logging.error("No registrations provided after normalization/deduplication")
        return

    logging.info("Starting scrape for %d registrations", len(registrations))

    records: List[VehicleRecord] = []
    summary: List[Dict[str, Any]] = []

    with CarCheckScraper(headless=not args.headful) as scraper:
        for idx, reg in enumerate(registrations, start=1):
            logging.info("[%d/%d] %s", idx, len(registrations), reg)
            record, missing, status = scraper.scrape_registration(reg)
            records.append(record)

            summary.append(
                {
                    "Registration": reg,
                    "status": status,
                    "missing_field_count": len(missing),
                    "missing_fields": "|".join(missing),
                }
            )

            if missing:
                logging.info("%s | missing fields: %s", reg, ", ".join(missing))

    df = build_dataframe(records)
    df.to_csv(args.output_csv, index=False)
    write_missing_summary(args.missing_csv, summary)

    logging.info("Main CSV written: %s", args.output_csv)
    logging.info("Missing summary written: %s", args.missing_csv)


def main() -> None:
    """CLI entrypoint.

    Paste your registration list into `default_registrations` if not using --input-csv.
    """
    args = parse_args()
    setup_logging(args.log_file, args.verbose)

    # Paste your list here when not using --input-csv.
    default_registrations = ["OW16EEX", "AB12CDE", "XY99ZZZ"]

    if args.input_csv:
        registrations = load_registrations_from_csv(args.input_csv, args.input_column)
    else:
        registrations = default_registrations

    run(registrations, args)


if __name__ == "__main__":
    main()
