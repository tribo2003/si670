"""Optional entry point for exporting the raw data."""


def main():
    from preprocessing import download_raw_data
    download_raw_data()


if __name__ == "__main__":
    main()
