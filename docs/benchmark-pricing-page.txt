Create a modern, responsive SaaS pricing page using HTML, CSS,
and vanilla JavaScript.

Create three separate files:
- index.html — HTML structure and content
- styles.css — All styling, animations, and responsive layouts
- script.js — All JavaScript logic and interactivity

Requirements:

1. Pricing plans
   - Starter: $10/month
   - Professional: $25/month
   - Enterprise: $50/month

2. Billing toggle
   - Monthly and yearly billing options.
   - Yearly billing provides a 20% discount.
   - Dynamically update all prices when switching billing periods.
   - Display the total yearly cost when yearly billing is selected.
   - Show a "Save 20%" badge next to the yearly option.
   - Animate price changes smoothly.

3. Design
   - Modern, premium SaaS aesthetic.
   - Clean typography and balanced whitespace.
   - Three side-by-side pricing cards on desktop.
   - Highlight the Professional plan with a "Most Popular" badge.
   - Each card must contain a plan name, short description,
     price, at least five features, and a call-to-action button.
   - Use checkmark icons for included features.
   - Include subtle shadows, rounded corners, gradients,
     hover effects, and smooth transitions.
   - Support light and dark modes with a working theme toggle.
   - Make the layout fully responsive for mobile and tablet.

4. Functionality
   - All buttons and toggles must work.
   - Clicking a plan button opens a styled confirmation modal
     showing the selected plan, billing period, and price.
   - Remember the selected theme and billing period using
     localStorage.
   - Support keyboard navigation and accessibility.
   - Allow closing the modal with the Escape key.

5. Technical constraints
   - Use only HTML5, CSS3, and vanilla JavaScript.
   - No external frameworks, libraries, or dependencies.
   - Use inline SVG icons.
   - Use CSS custom properties for colors and themes.
   - No inline CSS or JavaScript.
   - Correctly link all three files using relative paths.
   - Keep the code clean, organized, and maintainable.
   - The page must work offline by opening index.html directly.

6. File structure

   pricing-page/
   ├── index.html
   ├── styles.css
   └── script.js

Aim for a polished, production-quality design comparable to
a premium technology startup's website. Avoid generic templates
and demonstrate creativity in the visual design.

Create all three files directly in the working directory.
Do not combine them into a single file.
Do not leave placeholders, TODOs, or incomplete functionality.

7. Verification (required when you have filesystem access)

Use the shared offline Playwright verifier. Build accessible markup
so it can exercise the page without relying on CSS classes or IDs:
- Use one article per plan with its exact name as a heading, a list
  of features using li, and one plan button. Display prices in $.
- Use buttons with visible Monthly and Yearly labels, a visible
  Save 20% badge, and a button named Toggle theme.
- Use a dialog with accessible Close, Cancel and Confirm buttons.
  Move focus inside on open and return it to the opener on close.
  Show the plan, Monthly or Yearly, and the per-month price inside.
- Keep controls readable and reachable on mobile. Avoid extra actions.

From the pricing-page working directory run exactly this command once:
node "$HOME/dev/badger-inference/tools/pricing/verify.cjs"

The script checks files and offline loading, desktop layout, prices,
theme and billing persistence, keyboard and modal behavior, and mobile
layout. Do not write, modify or substitute any tests. Do not install
anything, start a server, or run other verification commands.
If it reports FAIL, fix only the application and run:
node "$HOME/dev/badger-inference/tools/pricing/verify.cjs" --retry

The verifier selects failed checks automatically. Allow at most two
repair rounds. Stop on PASS, BLOCKED, or the second failed retry.
If the script cannot run, report BLOCKED. Report the result, failures
and retry count, then stop.

If you do not have filesystem access, return the complete
contents of each file in a separate code block with its
filename clearly indicated.
