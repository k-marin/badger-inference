from unittest import TestCase

from badger_inference.adapters.deepseek_text import continuation, web_bundle


class WebBundle(TestCase):
    def setUp(self):
        self.task = "Create three separate files: page.html, main.css, ui.js"
        self.files = self.detect(self.task)

    def detect(self, text):
        return web_bundle({"messages": [{"role": "user", "content": text}]})

    def test_requires_clear_file_list(self):
        self.assertEqual(len(self.files), 3)
        self.assertFalse(self.detect(self.task.replace("Create", "Review")))
        self.assertFalse(self.detect(self.task + " or app.js"))
        self.assertFalse(self.detect("Create a single HTML file."))

    def test_resume_open_and_closed_sections(self):
        html = "## page.html\n```html\n<html></html>"
        css = continuation(html, self.files)
        self.assertEqual(css, "\n```\n\n## main.css\n\n```css\n")
        text = html + css + "body {}\n```"
        js = continuation(text, self.files)
        self.assertEqual(js, "\n\n## ui.js\n\n```javascript\n")
        self.assertFalse(continuation(text + js, self.files))
        self.assertEqual(continuation(text + js + "run()", self.files), "\n```")
        self.assertFalse(continuation(text + js + "run()\n```", self.files))

    def test_leave_unrelated_output_alone(self):
        for text in ("No.", "```css\np {}", "```html\n", "```html\ntext\n```\nMore"):
            self.assertFalse(continuation(text, self.files))

    def test_stop_at_third_complete_file(self):
        from badger_inference.adapters.deepseek_text import complete
        html = "```html\n<html></html>\n```\n"
        css = "```css\nbody {}\n```\n"
        js = "```js\nrun()\n```"
        self.assertTrue(complete(html+css+js, self.files))
        for bad in (html+css, html+css+js[:-1], html*3, html+css+js.replace("run()", "")):
            self.assertFalse(complete(bad, self.files))
