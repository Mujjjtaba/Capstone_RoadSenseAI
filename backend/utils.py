"""Utility helpers for file validation, EXIF GPS extraction, and safe storage."""
import uuid
from pathlib import Path
from typing import Optional

from PIL import Image, ExifTags


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB


def generate_unique_filename(original_name: str, default_ext: str = ".jpg") -> str:
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS and ext not in ALLOWED_VIDEO_EXTENSIONS:
        ext = default_ext
    return f"{uuid.uuid4().hex}{ext}"


def _dms_to_decimal(dms, ref: str) -> float:
    degrees = float(dms[0])
    minutes = float(dms[1])
    seconds = float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ("S", "W"):
        decimal = -decimal
    return round(decimal, 6)


def extract_exif_gps(image_path: Path) -> Optional[dict]:
    """
    Attempt to extract GPS latitude/longitude from image EXIF metadata.
    Returns None if no valid GPS metadata exists (never invents coordinates).
    """
    try:
        with Image.open(image_path) as img:
            exif_raw = img.getexif()
            if not exif_raw:
                return None

            gps_ifd = None
            for tag_id, value in exif_raw.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                if tag_name == "GPSInfo":
                    gps_ifd = exif_raw.get_ifd(tag_id)
                    break

            if not gps_ifd:
                return None

            gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat = gps_data.get("GPSLatitude")
            lat_ref = gps_data.get("GPSLatitudeRef")
            lon = gps_data.get("GPSLongitude")
            lon_ref = gps_data.get("GPSLongitudeRef")

            if lat and lat_ref and lon and lon_ref:
                return {
                    "latitude": _dms_to_decimal(lat, str(lat_ref)),
                    "longitude": _dms_to_decimal(lon, str(lon_ref)),
                    "source": "gps_exif",
                }
    except Exception:
        return None
    return None
