# jkang.dev

Source for my personal site and CV.

## Editing the text

All copy lives in [`content.toml`](content.toml). The home page and the CV share
the publications list, so a new paper is added once. When the CV changes, update
the date under `[cv]`.

## Building

Requires Python 3.11 or later.

```sh
pip install -r requirements.txt
python build.py --serve
```

`build.py` writes the site to `dist/` and, with `--serve`, previews it at
<http://localhost:8000>; omit `--serve` to build without the server. `dist/` is
purely static, so any web host can serve it.

For a PDF of the CV, use the button on the CV page or print that page.

## Repository layout

| | |
|---|---|
| `content.toml` | Site copy |
| `templates/` | Templates for the two pages |
| `static/` | Styles (colours at the top of `style.css`), the script that drives the cars, icons and the share image |
| `town.py` | Draws the roads, the data stack, the splats and the logo |
| `build.py` | Builds the site and subsets the Korean font to the characters used |
| `tools/images.js` | Regenerates the icons and share image; run after changing the drawing, colours or name |

## The drawing

The road network is Town04 from the [CARLA](https://carla.org) simulator, drawn
from route waypoints in [HPC-CARLA](https://github.com/jeykang/HPC-CARLA) that
originate in [TransFuser](https://github.com/autonomousvision/transfuser) (MIT
licence).

## Fonts

[Archivo](https://github.com/Omnibus-Type/Archivo) for Latin and
[Pretendard](https://github.com/orioncactus/pretendard) for Korean, both under
the SIL Open Font License (copies in `fonts/`).
