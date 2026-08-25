// static/script.js

document.addEventListener('DOMContentLoaded', () => {
    // --- Sticky Header on Scroll ---
    const header = document.getElementById('main-header');
    if (header) {
        window.addEventListener('scroll', () => {
            if (window.scrollY > 50) {
                header.classList.add('scrolled');
            } else {
                header.classList.remove('scrolled');
            }
        });
    }

    // --- Active Nav Link Highlighting ---
    const navLinks = document.querySelectorAll('nav a');
    const currentPath = window.location.pathname;
    navLinks.forEach(link => {
        // Handle the root path ('/') correctly
        if (link.getAttribute('href') === '/' && currentPath === '/') {
            link.classList.add('active');
        } else if (link.getAttribute('href') !== '/' && currentPath.startsWith(link.getAttribute('href'))) {
            link.classList.add('active');
        }
    });

    // --- (NEW) Theme Toggle Logic ---
    const themeToggle = document.getElementById('theme-checkbox');

    // This function sets the theme based on the stored value or system preference.
    // It's called immediately by the script in the <head> to prevent flashing.
    const applyTheme = () => {
        const currentTheme = localStorage.getItem('theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
        document.documentElement.setAttribute('data-theme', currentTheme);
        if (themeToggle) {
            themeToggle.checked = currentTheme === 'dark';
        }
    };

    // Add the event listener for when the user clicks the toggle
    themeToggle?.addEventListener('change', function() {
        if (this.checked) {
            document.documentElement.setAttribute('data-theme', 'dark');
            localStorage.setItem('theme', 'dark'); // Save the choice
        } else {
            document.documentElement.setAttribute('data-theme', 'light');
            localStorage.setItem('theme', 'light'); // Save the choice
        }
    });

    // Apply the theme when the page loads
    applyTheme();
});
