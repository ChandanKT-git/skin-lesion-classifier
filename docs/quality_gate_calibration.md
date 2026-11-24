# Upload blur gate calibration

## Method

The gate computes variance of the 3×3 OpenCV Laplacian (`CV_64F`) on an 8-bit RGB-to-gray conversion of the decoded upload. It first applies the image's EXIF orientation and removes metadata. The score is calculated at the original uploaded resolution, before the DINOv2 resize/crop, tensor conversion, or normalization. The UI preview uses this same oriented, sanitized image.

## Local HAM10000 sample

A reproducible simple random sample of 500 source JPEGs was selected from the locally available HAM10000 image directories with Python seed `2411`. All 500 sampled images were 600×450. Using the same Laplacian calculation as the application, the score distribution was:

| Percentile | Score |
|---:|---:|
| 1st | 16.03 |
| 5th | 21.97 |
| 25th | 34.25 |
| Median | 47.41 |
| 75th | 82.96 |
| 90th | 136.79 |

In this sample, 80.4% of source images scored below 100, while 3.8% scored below 20. A low-scoring example (13.04) was visually inspected and appeared defocused. Thus, 100 was not a suitable hard rejection cutoff for these 600×450 dermoscopy images.

## Configured behavior

- `blur_threshold: 20.0`: reject scores below this floor. This is near the sampled fifth percentile and retains most images from the source dataset while still rejecting the visibly defocused low-tail example.
- `blur_warning_threshold: 35.0`: scores from 20 up to 35 pass the gate and receive a focus advisory. The boundary is near the sampled lower quartile. The advisory does not block inference.

The reported example score of 95.6 is above both configured boundaries and now proceeds without a blur rejection. Severe blur remains a hard failure. Format, decodability, and minimum resolution checks remain unchanged.

## Limits

This is an operational threshold calibration against the texture distribution of a sample of HAM10000 images, not a clinically validated image-quality standard. HAM10000 does not provide blur labels. Laplacian variance is sensitive to scene texture, focus, resampling, and JPEG quantization/ringing; compression can move an individual score in either direction. On the sampled image scoring 94.72, the exact DINOv2 resize-to-256-short-edge plus center-crop-to-224 transform changed the score to 131.65, while JPEG quality-80 recompression changed it to 66.14. This is why the gate scores the original decoded upload before that model transform and always evaluates pixels decoded from the actual uploaded bytes. The gate uses a lower-tail rejection floor plus a non-blocking warning. A clinical image-quality study would be needed to validate sensitivity for genuinely unusable images across cameras and compression settings.
