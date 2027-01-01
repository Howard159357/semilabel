// Loaded in <head>, before the page is drawn, so a light-theme page does not flash dark. Dark unless chosen.
if (localStorage.slTheme === 'light') document.documentElement.dataset.theme = 'light';
