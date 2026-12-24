# jkang.dev

Source for my personal site and CV.

## Editing the text

Most of the copy lives in [`content.toml`](content.toml). The home page and the
CV share the publications list, so a new paper is added once. When the CV
changes, update the date under `[cv]`.

The caption under the home page drawing, the main section headings, the menu and
button labels, the footer line and the CV page's search description are in
`templates/`. The Pause and Play labels are also set in `static/site.js`, and
the tier names on the data stack are in `build.py`.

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

## Publishing

[`.github/workflows/publish.yml`](.github/workflows/publish.yml) builds the site
on pull requests and, on pushes to `main`, publishes it to <https://jkang.dev>
through GitHub Pages. The workflow can also be run manually from the Actions tab.

In the repository settings, the Pages source must be set to GitHub Actions. The
custom domain is configured there as well.

## Repository layout

| | |
|---|---|
| `content.toml` | Most of the site copy |
| `templates/` | Templates for the two pages, including their fixed text |
| `static/` | Styles (colours at the top of `style.css`), the script that drives the cars, icons and the share image |
| `town.py` | Draws the roads, the data stack, the splats and the logo |
| `build.py` | Builds the site and subsets the Korean font to the characters used |
| `tools/images.js` | Regenerates the icons and share image; run after changing the drawing, colours, name, tagline or lead sentence |

## The drawing

The road network is Town04 from the [CARLA](https://carla.org) simulator, drawn
from route waypoints in [HPC-CARLA](https://github.com/jeykang/HPC-CARLA) that
originate in [TransFuser](https://github.com/autonomousvision/transfuser) (MIT
licence).

## Fonts

[Archivo](https://github.com/Omnibus-Type/Archivo) for Latin and
[Pretendard](https://github.com/orioncactus/pretendard) for Korean, both under
the SIL Open Font License (copies in `fonts/`).
