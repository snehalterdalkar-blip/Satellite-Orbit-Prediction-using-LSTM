import os
import requests
from datetime import datetime, timedelta
from tqdm import tqdm


# ============================================================
# SETTINGS
# ============================================================

YEAR = 2024

# This automatically points to:
# Satellite_Orbit_LSTM/data/raw/sp3_2024/

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "sp3_2024"
)

# NOAA NCN S3 bucket
BASE_URL = (
    "https://noaa-cors-pds.s3.amazonaws.com"
    "/rinex"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_file(url, output_path):

    if os.path.exists(output_path):

        print(
            f"Already exists: "
            f"{os.path.basename(output_path)}"
        )

        return True

    try:

        response = requests.get(
            url,
            stream=True,
            timeout=60
        )

        if response.status_code != 200:

            print(
                f"FAILED [{response.status_code}]: "
                f"{os.path.basename(output_path)}"
            )

            return False

        total_size = int(
            response.headers.get(
                "content-length",
                0
            )
        )

        with open(output_path, "wb") as file:

            with tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=os.path.basename(output_path)
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:

                        file.write(chunk)

                        progress.update(
                            len(chunk)
                        )

        return True

    except Exception as error:

        print(
            f"ERROR: "
            f"{os.path.basename(output_path)}"
        )

        print(error)

        return False


# ============================================================
# DOWNLOAD ALL DAYS
# ============================================================

start_date = datetime(YEAR, 1, 1)

end_date = datetime(
    YEAR + 1,
    1,
    1
)

current_date = start_date

successful = 0
failed = 0


while current_date < end_date:

    # --------------------------------------------------------
    # DAY OF YEAR
    # --------------------------------------------------------

    doy = current_date.timetuple().tm_yday

    # --------------------------------------------------------
    # FILE NAME
    # --------------------------------------------------------

    filename = (
        f"IGS0OPSFIN_"
        f"{YEAR}{doy:03d}0000_"
        f"01D_15M_ORB.SP3.gz"
    )

    # --------------------------------------------------------
    # S3 URL
    # --------------------------------------------------------

    url = (
        f"{BASE_URL}/"
        f"{YEAR}/"
        f"{doy:03d}/"
        f"{filename}"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    print(
        f"\n[{doy}/366] "
        f"{filename}"
    )

    if download_file(
        url,
        output_path
    ):

        successful += 1

    else:

        failed += 1

    current_date += timedelta(
        days=1
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)

print(f"Year       : {YEAR}")
print(f"Successful : {successful}")
print(f"Failed     : {failed}")

print(
    f"Location   : {OUTPUT_DIR}"
)