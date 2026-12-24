# jkang.dev

The source of my personal page and CV.

## Changing what it says

All the text is in [`content.toml`](content.toml). The home page and the CV read
the same list of publications, so a new paper is entered once. Update the date
under `[cv]` when the CV changes.

## Building it

Needs Python 3.11 or later.

```sh
pip install -r requirements.txt
python build.py --serve
```

This writes the site to `dist/` and shows it at <http://localhost:8000>. Leave
out `--serve` to build only. Everything in `dist/` is static, so any web host
can serve it.

The PDF version of the CV comes from the button on the CV page, or from printing
that page.

## Where things are

| | |
|---|---|
| `content.toml` | The text |
| `templates/` | The two pages |
| `static/` | Styles, the script that drives the cars, icons and the share image. Colours are at the top of `style.css` |
| `town.py` | Draws the roads, the data stack, the splats and the logo |
| `build.py` | Puts it all together, and cuts the Korean font down to the characters in use |
| `tools/images.js` | Remakes the icons and the share image. Run it after changing the drawing, the colours or the name |

## The drawing

The roads are Town04, a map from the [CARLA](https://carla.org) simulator. They
are drawn from the route waypoints in
[HPC-CARLA](https://github.com/jeykang/HPC-CARLA), which come from
[TransFuser](https://github.com/autonomousvision/transfuser) (MIT licence).

## Fonts

[Archivo](https://github.com/Omnibus-Type/Archivo) for Latin and
[Pretendard](https://github.com/orioncactus/pretendard) for Korean, both under
the SIL Open Font License. The licences are in `fonts/`.
