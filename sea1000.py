from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
LOCAL_DATASET = HERE.parent / "sea1000-huggingface"
REPO_ID = "HuyNgo/SEA1000"


def dataset_root(local_dir, revision):
    if local_dir is not None:
        return local_dir.resolve()
    if revision is None and (LOCAL_DATASET / "data" / "entities.parquet").is_file():
        return LOCAL_DATASET

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["data/entities.parquet", "data/kb.parquet", "data/images/*.parquet"],
    ))


class Sea1000:
    def __init__(self, root):
        data = root / "data"
        self.entities = {}
        for entity in pq.read_table(data / "entities.parquet").to_pylist():
            entity_id = entity["entity_id"]
            if entity_id in self.entities:
                raise ValueError(f"Duplicate entity ID {entity_id}")
            self.entities[entity_id] = entity

        self.images = defaultdict(list)
        self.locations = {}
        for path in sorted((data / "images").glob("*.parquet")):
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                rows = parquet.read_row_group(group, columns=["entity_id", "image_id"])
                for index, row in enumerate(rows.to_pylist()):
                    entity_id, image_id = row["entity_id"], row["image_id"]
                    if entity_id not in self.entities or image_id in self.locations:
                        raise ValueError(f"Invalid or duplicate image index entry {image_id}")
                    self.images[entity_id].append(image_id)
                    self.locations[image_id] = (path, group, index)

        missing = self.entities.keys() - self.images.keys()
        if missing or not self.entities:
            raise ValueError(f"Missing entity or image data ({len(missing)} entities without images)")
        for ids in self.images.values():
            ids.sort()
        self.kb_path = data / "kb.parquet"

    def assignments(self, entity_count, seed):
        strata = defaultdict(list)
        for entity_id, row in sorted(self.entities.items()):
            strata[row["country"], row["category"]].append(entity_id)
        random = Random(seed)
        ordered = []
        for key in sorted(strata):
            random.shuffle(strata[key])
            ordered.extend(strata[key])
        shard_count = (len(ordered) + entity_count - 1) // entity_count
        return [sorted(ordered[i::shard_count]) for i in range(shard_count)]

    def knowledge(self, entity_ids):
        ids = set(entity_ids)
        by_entity = defaultdict(list)
        seen = set()
        for row in pq.read_table(self.kb_path).to_pylist():
            entity_id = row["entity_id"]
            if entity_id not in ids:
                continue
            source = row["subpassage_id"]
            if source in seen or not source or not row["text"]:
                raise ValueError(f"Invalid or duplicate subpassage ID {source!r} for {entity_id}")
            seen.add(source)
            by_entity[entity_id].append({
                "subpassage_id": source,
                "aspect_id": row["aspect_id"],
                "text": row["text"],
            })
        missing = ids - by_entity.keys()
        if missing:
            raise ValueError(f"Missing KB for {', '.join(sorted(missing))}")
        return by_entity

    @staticmethod
    @lru_cache(maxsize=2)
    def _image_group(path, group):
        return pq.ParquetFile(path).read_row_group(group, columns=["image"])["image"]

    def image(self, image_id):
        path, group, index = self.locations[image_id]
        entry = self._image_group(path, group)[index].as_py()
        if not entry or not entry["bytes"]:
            raise ValueError(f"No embedded bytes for {image_id}")
        return entry["bytes"]
