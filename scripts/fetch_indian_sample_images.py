"""Download publicly licensed Indian vehicle photos from Wikimedia Commons.

Populates input_images/validation/ and input_images/test/ with zero overlap
between splits and records full provenance + license metadata in
input_images/dataset_sources.csv.
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AdvancedLicensePlateDetectionAcademicProject/1.0 (https://github.com/Jeyaarikaran/License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier)"

ALLOWED_LICENSE_PREFIXES = ("cc0", "cc by", "cc-by", "public domain", "pd")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Category -> (target_limit, scenario_tag, contains_plate)
CATEGORY_PLAN: List[Tuple[str, int, str, str]] = [
    ("Category:License_plates_of_India", 6, "indian_license_plate", "yes"),
    ("Category:Cars_in_India", 4, "indian_car_front_or_rear", "yes"),
    ("Category:Automobiles_in_India", 3, "indian_automobile", "yes"),
    ("Category:Trucks_in_India", 3, "indian_commercial_truck", "yes"),
    ("Category:Buses_in_India", 2, "indian_commercial_bus", "yes"),
    ("Category:Motorcycles_of_India", 2, "indian_motorcycle", "yes"),
    ("Category:Road_traffic_in_India", 2, "indian_multi_vehicle_traffic", "yes"),
    ("Category:Roads_in_India", 2, "negative_control_road_scene", "no"),
]


def _api_get(params: Dict[str, str]) -> Dict:
    query = urllib.parse.urlencode({**params, "format": "json"})
    url = f"{COMMONS_API}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _slugify(text: str, max_len: int = 42) -> str:
    stem = Path(text).stem
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return (cleaned[:max_len] or "vehicle").strip("_")


def _license_ok(license_name: str) -> bool:
    low = license_name.strip().lower()
    return any(low.startswith(prefix) for prefix in ALLOWED_LICENSE_PREFIXES)


def fetch_category_candidates(
    category: str,
    limit: int,
    scenario_tag: str,
    contains_plate: str,
    seen_titles: Set[str],
) -> List[Dict[str, str]]:
    """Query Wikimedia Commons API for openly licensed JPEG/PNG photos in a category."""
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": "40",
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1280",
    }
    data = _api_get(params)
    pages = data.get("query", {}).get("pages", {})
    collected: List[Dict[str, str]] = []

    for page in pages.values():
        title = page.get("title", "")
        if not title or title in seen_titles:
            continue
        info_list = page.get("imageinfo", [])
        if not info_list:
            continue
        info = info_list[0]
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
        mime = str(info.get("mime", "")).lower()
        if width < 400 or height < 250:
            continue
        if mime not in ("image/jpeg", "image/png"):
            continue

        extmeta = info.get("extmetadata", {})
        license_short = str(extmeta.get("LicenseShortName", {}).get("value", "")).strip()
        if not _license_ok(license_short):
            continue

        download_url = info.get("thumburl") or info.get("url")
        page_url = info.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(title)}"
        if not download_url:
            continue

        ext = ".png" if mime == "image/png" else ".jpg"
        seen_titles.add(title)
        collected.append(
            {
                "title": title,
                "ext": ext,
                "download_url": download_url,
                "source_url": page_url,
                "license": license_short,
                "scenario_tag": scenario_tag,
                "contains_plate": contains_plate,
            }
        )
        if len(collected) >= limit:
            break

    return collected


def _download_file(url: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    target_path.write_bytes(data)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    val_dir = project_root / "input_images" / "validation"
    test_dir = project_root / "input_images" / "test"
    sources_csv = project_root / "input_images" / "dataset_sources.csv"

    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    seen_titles: Set[str] = set()
    all_items: List[Dict[str, str]] = []

    print("Querying Wikimedia Commons for publicly licensed Indian vehicle photos...")
    for category, limit, scenario_tag, contains_plate in CATEGORY_PLAN:
        try:
            items = fetch_category_candidates(
                category, limit, scenario_tag, contains_plate, seen_titles
            )
            print(f"  {category:38s} -> found {len(items)} eligible images")
            all_items.extend(items)
            time.sleep(0.25)
        except Exception as exc:
            print(f"  [WARN] Failed querying {category}: {exc}")

    if not all_items:
        raise RuntimeError(
            "No images could be fetched from Wikimedia Commons. Check internet access and retry."
        )

    # Alternate assignment between validation (up to 10) and test (remaining) with zero overlap
    val_count = 0
    test_count = 0
    csv_rows: List[Dict[str, str]] = []

    for idx, item in enumerate(all_items, start=1):
        if val_count < 10 and idx % 2 == 1:
            split = "validation"
            out_dir = val_dir
            val_count += 1
        else:
            split = "test"
            out_dir = test_dir
            test_count += 1

        slug = _slugify(item["title"].replace("File:", ""))
        filename = f"india_{idx:02d}_{slug}{item['ext']}"
        dest = out_dir / filename

        try:
            _download_file(item["download_url"], dest)
            print(f"  Saved [{split:10s}] {filename} ({item['license']})")
            csv_rows.append(
                {
                    "image_filename": filename,
                    "split": split,
                    "scenario_tag": item["scenario_tag"],
                    "source_url_or_capture": item["source_url"],
                    "license_or_permission": item["license"],
                    "contains_plate": item["contains_plate"],
                    "notes": f"Downloaded from Wikimedia Commons ({item['title']})",
                }
            )
        except Exception as exc:
            print(f"  [WARN] Failed downloading {filename}: {exc}")

    fieldnames = [
        "image_filename",
        "split",
        "scenario_tag",
        "source_url_or_capture",
        "license_or_permission",
        "contains_plate",
        "notes",
    ]
    with sources_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(
        f"\nCompleted! Validation: {val_count} images, Test: {test_count} images.\n"
        f"Source & license log written to: {sources_csv}"
    )


if __name__ == "__main__":
    main()
