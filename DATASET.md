# Dataset

VisionCart uses **YOLOv8n pretrained on the COCO dataset**. No additional
training or fine-tuning was done for this project, and no custom dataset was
collected.

## COCO (Common Objects in Context)

| Item | Detail |
|---|---|
| Task used here | Object detection |
| Classes | 80 everyday object categories |
| Training split (train2017) | About 118,000 images |
| Validation split (val2017) | 5,000 images |
| Website | https://cocodataset.org |

The dataset is not stored in this repository because of its size. It is **not
needed to run the application**: only the pretrained weights file `yolov8n.pt`
is needed, which is downloaded on first use.

## How the classes are used

- All 80 classes can be detected.
- `src/prices.py` gives a sample price in INR to the classes that are billed.
- Classes priced `None` (such as people, animals, vehicles, furniture and large
  appliances) are detected but not billed.
- Prices are illustrative values written for this project. They are not part of
  COCO and are not live market prices.

## Limitations of the dataset

- COCO labels object categories, not brands, sizes or product codes.
- Bread, biscuits, pens and pencils are not COCO classes. Detecting them needs
  custom-trained weights.

## Reference

T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014.
