"""Standalone script to download GlobalWeatherRepository.csv into data/."""

from src.data_loader import download_dataset, find_dataset_path


def main() -> None:
    existing = find_dataset_path()
    if existing is not None:
        print(f"Dataset already present at: {existing}")
        return
    print("Downloading GlobalWeatherRepository.csv...")
    path = download_dataset()
    print(f"Dataset saved to: {path}")


if __name__ == "__main__":
    main()
