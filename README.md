# Unnamed AI Project

Unnamed AI Project (UAIP) is the project of Monica Di Maio (CS Cl. 2030, Purdue) and Nadia Salahutdin (ME Cl. 
2030, Purdue). The purpose of this project is to create AI Modules that can run on local models (ie Qwen) to enhance the 
capabilities to those of advance models without rate limits or data center prices and ecological impacts. 

UAIP does NOT advocate for the mass spread of AI datacenters in small communities, AI generated media commonly 
referred to as AI "Art", "Music", etc. UAIP discourages use of their program and software for those experiencing 
signs of AI psychosis or overdependence. 

All use must follow the license document.

## Models

All models currently (12/20/2026) run off of Qwen2.5-7B models. This allows for the models when integrated with QLoRAs 
to be run on low-end hardware and achieve high-end tasks.

Currently (12/20/2026) there is one model that is currently being trained being the Computer Science/Coding model: 
Camilia. Camilia is a coding agent trained on stack overflow, LeetCode, and common syntax issues. The model utilizes 
attention projections to on syntax issues and stack overflow. Then the model then uses MLP projections on hand selected 
LeetCode problems. 

## Download 

Currently (12/20/2026) we have no models available for download. However, anyone is more than welcome to clone the repo 
and train their own versions, minding the license.

## Running the desktop app <!-- 🟢 new section: how to launch the Tauri app -->

The desktop app opens Camilla's UI in its own window. It needs [Ollama](https://ollama.com) installed and a <!-- 🟢 -->
trained GGUF at `artifacts/camilla-q4.gguf`. From the repo root: <!-- 🟢 -->

```bash
ollama create camilla -f Modelfile   # one-time: register the model with Ollama   🟢
cd desktop && cargo run              # build (first time ~1 min) and open the window   🟢
```

On Fedora, install the system libraries once first: <!-- 🟢 Tauri needs WebKitGTK/GTK dev packages to build -->

```bash
sudo dnf install webkit2gtk4.1-devel librsvg2-devel libappindicator-gtk3-devel libxdo-devel   # 🟢
```

## Contribution

If you wish to contribute to the programming and software aspect of it please contact Monica or open a pull request 
with what you wish to contribute. If you wish to contribute to the design of the current hardware or training 
server please contact Nadia.

