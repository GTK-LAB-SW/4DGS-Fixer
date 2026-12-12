# 4DGS-Fixer project page

This branch contains the [4DGS-Fixer project page](https://gtk-lab-sw.github.io/4DGS-Fixer/). The [implementation and setup instructions](https://github.com/GTK-LAB-SW/4DGS-Fixer/tree/main) live on the `main` branch.

## Preview

Open `index.html` directly, or run the following command from the folder containing it.

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Visit [the local preview](http://127.0.0.1:8000/). The figures and scene comparisons use local files. The web fonts and button icons load from Google Fonts, cdnjs and jsDelivr.

## GitHub Pages

Place `index.html`, `styles.css`, `script.js` and `assets/` at the root of the `project-page` branch. In the repository's Pages settings, select **Deploy from a branch**, choose **project-page** and **/ (root)**, then save.

After the first deployment, check the published URL in [Pages settings](https://github.com/GTK-LAB-SW/4DGS-Fixer/settings/pages). If the site uses a custom domain, update the project page links in both README files.

## Page assets

- `assets/logos/` contains the three affiliation logos.
- `assets/method/pipeline.png` shows the two stages of the method.
- `assets/results/qualitative_paper.jpg` compares ground truth, 4C4D and 4DGS-Fixer.
- `assets/sliders/` contains the opening comparison and six pairs of held-out views. Each pair compares dense initialization with 4DGS-Fixer.
