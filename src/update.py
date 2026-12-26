"""Download the latest 26/27 results and rebuild the data: python src/update.py"""
import io
import sys
import urllib.request

import pandas as pd

import clean
import features

URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
TARGET = clean.RAW_DIR / "26_27.csv"


def main() -> None:
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(request, timeout=30).read()

    # check the download before it replaces the good file
    temp = TARGET.with_suffix(".tmp")
    temp.write_bytes(data)
    try:
        new = clean.clean_season(temp)
        if set(new.Div) != {"E0"} or set(new.season) != {clean.CURRENT_SEASON}:
            sys.exit("Downloaded file is the wrong league or season. Nothing changed.")
        if TARGET.exists() and len(new) < len(pd.read_csv(io.BytesIO(TARGET.read_bytes()),
                                                          encoding_errors="replace")
                                              .dropna(how="all")):
            sys.exit("Downloaded file has fewer matches than yours. Nothing changed.")
        temp.replace(TARGET)
    finally:
        temp.unlink(missing_ok=True)

    clean.main()
    features.main()
    print(f"\nUp to date. Latest result: {new.Date.max():%d/%m/%Y}")


if __name__ == "__main__":
    main()