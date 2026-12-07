# Object library

These are the household objects and containers that multi-object tasks (`[scene]` in a task spec) draw from:
"put the toy cow in the teal bowl", "put everything in the white cereal bowl", "line up the objects".

| Path | What | In git |
| --- | --- | --- |
| `catalog.toml` | The curated objects. Each has a name for instructions, tags, size, mass, its frame (`inner_pos`/`inner_quat`), a container's interior, and its trial `grasp_rate`. | yes |
| `thumbs/<id>.png` | A small render of each catalogued object. | yes |
| `gso/` | The fetched Google Scanned Objects models (about 3 GB). | no |

## Getting the models

```sh
uv run --project python s2t-worker objects fetch
```

This command clones [kevinzakka/mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects) into `gso/`, pinned to commit `6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c`. The catalog refers to models by their path under `gso/`.

## How the catalog was made

1. `s2t-worker objects survey --out survey.jsonl --thumbs thumbs/` drops each model onto a plane and lets it come to rest. It then measures:
   - the model's frame: centred on its footprint at half height, with x along the long side;
   - its size;
   - its mass, from its volume at 350 kg/m³ (2,000 kg/m³ for containers), clipped to a sensible range;
   - for containers, the interior, found from a height map: the opening, the floor and the rim.
2. Items are kept when their short side fits the SO-101's jaws (5.5 cm or less), they are at most 16 cm tall, and they don't roll.

   Containers are kept when their opening takes a small item, their rim is at most 10 cm high and they are at most 22 cm long.

   Each kept object was then named and tagged by hand from its thumbnail.
3. `s2t-worker objects trials --bundle <bundle.json> --out trials.jsonl` has the scripted expert move each item alone: pick it up, carry it, set it down at a spot, and let go. It runs 4 tries per item. The fraction that end with the item resting at the spot is its `grasp_rate`. Tasks keep items above a minimum (`min_grasp_rate`), so experts only meet objects they handle cleanly.

## Licences and attribution

The 3D models are from **Google Scanned Objects** by Google Research: Laura Downs, Anthony Francis, Nate Koenig, Brandon Kinman, Ryan Hickman, Krista Reymann, Thomas B. McHugh and Vincent Vanhoucke, "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items", 2022, https://arxiv.org/abs/2204.11918.
- The meshes and textures, including the renders in `thumbs/`, are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The thumbnails were rendered from the original meshes by sim2tudio, so they are a modified form of them.

The MuJoCo MJCF conversions are by Kevin Zakka (obj2mjcf) and are licensed under the MIT License; see `gso/LICENSE` after fetching.

sim2tudio is not affiliated with Google Research.
