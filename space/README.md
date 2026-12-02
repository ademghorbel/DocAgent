---
title: DocAgent
emoji: 📄
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Every fault, answered from the page.
---

DocAgent answers questions about industrial equipment manuals and cites the pages it read.
Exact fault codes are answered instantly from a catalog; anything else is read by the agent on a shared GPU
(a few questions per visitor per day).
Code and benchmark: https://github.com/ademghorbel/DocAgent
