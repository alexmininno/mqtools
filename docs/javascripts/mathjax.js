window.MathJax = {
  loader: {
    load: [
      "[tex]/boldsymbol",
      "[tex]/mathtools",
      "[tex]/textmacros",
      "[tex]/extpfeil"
    ]
  },
  tex: {
    packages: {
      "[+]": [
        "boldsymbol",
        "mathtools",
        "textmacros",
        "extpfeil"
      ]
    },
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true,
    tags: "ams",
    macros: {
      sslash: "\\mathbin{/\\mkern-5mu/}",
      bm: ["\\boldsymbol{#1}", 1]
    }
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex|md-ellipsis"
  }
};

if (typeof document$ !== "undefined") {
  document$.subscribe(() => {
    if (
      window.MathJax &&
      window.MathJax.startup &&
      window.MathJax.startup.promise
    ) {
      MathJax.startup.promise = MathJax.startup.promise.then(() => {
        MathJax.startup.output.clearCache();
        MathJax.typesetClear();
        MathJax.texReset();
        return MathJax.typesetPromise();
      });
    }
  });
}
