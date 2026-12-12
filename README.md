# 4DGS-Fixer Project Page

The [4DGS-Fixer project page](https://gtk-lab-sw.github.io/4DGS-Fixer/) presents the method and interactive comparisons across six Neural3DV scenes. See the [main branch](https://github.com/GTK-LAB-SW/4DGS-Fixer/tree/main) for the code and reproduction instructions.

## Local Preview

Open `index.html` in a browser or run this command from the branch root and visit [localhost](http://127.0.0.1:4174/).

```bash
python3 -m http.server 4174 --bind 127.0.0.1
```

## Deployment

Set **Settings → Pages → Source** to **GitHub Actions**. Each push to `project-page` then runs the [deployment workflow](.github/workflows/pages.yml), which publishes only `index.html`, `styles.css`, `script.js` and `assets/`.
