# src/runs/build_interim_annotations.py
from src.data.normalize_sn8_annotations import NormalizeAnnConfig, normalize_sn8_annotations

def main():
    cfg = NormalizeAnnConfig(
        data_root="data",
        use_aois=["germany", "louisiana_east"],
        road_thickness_px=5,
        overwrite=False,
    )
    normalize_sn8_annotations(cfg)

if __name__ == "__main__":
    main()