# HAM10000 — put the dataset here

This is the **only** location the training pipeline reads HAM10000 from.
Paths are wired in `configs/config.yaml` (`data.metadata_path` and `data.image_dirs`).

## Expected layout (10,015 images)

```
data/HAM10000/
  HAM10000_metadata.csv
  images_part1/          # unzip HAM10000_images_part_1 here
    ISIC_0024306.jpg
    ...
  images_part2/          # unzip HAM10000_images_part_2 here
    ISIC_0029306.jpg
    ...
```

## How to load it

1. Download from [Harvard Dataverse (HAM10000)](https://doi.org/10.7910/DVN/DBW86T) or [Kaggle HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).
2. Place `HAM10000_metadata.csv` in this folder (`data/HAM10000/`).
3. Unzip image archive part 1 into `images_part1/` (do **not** nest another folder).
4. Unzip image archive part 2 into `images_part2/`.
5. Confirm you have **10,015** JPEGs plus the metadata CSV.

If Kaggle extracts as `HAM10000_images_part_1/` and `HAM10000_images_part_2/`, rename those folders to `images_part1` and `images_part2`, or copy the `.jpg` files into the folders above.

`HAM10000Loader` joins `image_id` in the CSV to `{image_id}.jpg` across **both** image directories. Same-lesion photos (`lesion_id`) stay together for grouped CV — do not shuffle files into class folders.

## Do not put HAM10000 in these folders

| Folder | Purpose |
| --- | --- |
| `data/sanitized_images/` | EXIF-stripped PNGs from **opt-in** dashboard history |
| `artifacts/` | trained checkpoints, model bundles, reports |
| Streamlit upload | runtime inference only; not the training set |
