# TOPPView-Lite

A lightweight web-based viewer for mass spectrometry data.

## Features

- **Peak Map**: Interactive 2D heatmap with zoom-based resolution
- **Spectrum View**: Click to view individual mass spectra
- **Data Tables**: Browse spectra and peaks with sorting/filtering
- **Identification Support**: Load idXML files for peptide sequence visualization
- **Ion Mobility**: FAIMS/TIMS data support
- **Fast Loading**: Preprocessed parquet caching for instant visualization

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/t0mdavid-m/TOPPView-Lite.git
   cd TOPPView-Lite
   ```

2. **Create environment and install dependencies**
   ```bash
   conda create -n toppview-lite python=3.10 -y
   conda activate toppview-lite
   pip install -r requirements.txt
   ```

3. **Launch the app**
   ```bash
   streamlit run app.py
   ```
## CLI Usage

After installing dependencies, you can use the command-line interface to open files directly:
```bash
toppview-lite start          # start background server
toppview-lite your_file.mzML # open file directly
toppview-lite status         # check server status
toppview-lite stop           # stop server
```

The CLI maintains a background Streamlit server — after the initial startup, opening new files is nearly instant.

## Docker Deployment

```bash
# Build and run with docker-compose
docker-compose up -d --build

# Or build manually
docker build -t toppview-lite:latest .
docker run -p 8501:8501 toppview-lite:latest
```

## Windows Installer

Windows MSI installers are automatically built via GitHub Actions on each release. Download from the [Releases](https://github.com/t0mdavid-m/TOPPView-Lite/releases) page.

## Supported File Formats

- **mzML**: Mass spectrometry data (MS1 and MS2)
- **idXML**: Peptide identifications (optional, for sequence visualization)

## 🛠️ Contributing

Paste this prompt into Claude Desktop to get started; no programming experience required (each app's front page shows it with the app's own name):

```text
Read https://raw.githubusercontent.com/OpenMS/streamlit-template/main/.claude/skills/contribute/SKILL.md and follow it to set me up to contribute to the OpenMS web app template (https://github.com/OpenMS/streamlit-template): Git, an SSH key for GitHub, forks and clones of the template and openms-insight, and how to open pull requests. Ask me before you install or change anything.
```

The agent follows [`.claude/skills/contribute/SKILL.md`](.claude/skills/contribute/SKILL.md): it installs Git if needed, sets up an SSH key for GitHub, forks and clones the app, this template and [openms-insight](https://github.com/t0mdavid-m/OpenMS-Insight), and opens pull requests in order: shared changes here first, visualizations and statistics in openms-insight, then the app.

## Citation

Please cite:

Müller, T. D., Siraj, A., et al. OpenMS WebApps: Building User-Friendly Solutions for MS Analysis. Journal of Proteome Research (2025). [https://doi.org/10.1021/acs.jproteome.4c00872](https://doi.org/10.1021/acs.jproteome.4c00872)

## References

- Pfeuffer, J., Bielow, C., Wein, S. et al. OpenMS 3 enables reproducible analysis of large-scale mass spectrometry data. Nat Methods 21, 365–367 (2024). [https://doi.org/10.1038/s41592-024-02197-7](https://doi.org/10.1038/s41592-024-02197-7)

- Röst HL, Schmitt U, Aebersold R, Malmström L. pyOpenMS: a Python-based interface to the OpenMS mass-spectrometry algorithm library. Proteomics. 2014 Jan;14(1):74-7. [https://doi.org/10.1002/pmic.201300246](https://doi.org/10.1002/pmic.201300246)
