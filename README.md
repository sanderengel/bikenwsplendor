# Splendid: A Splendor Index for Links & Round Trips in the Danish Bicycle Node Network

Research Project, MSc in Data Science, IT University of Copenhagen.

Sander Engel Thilo ([saet@itu.dk](mailto:saet@itu.dk))

Supervised by Michael Szell.

Denmark's national bicycle node network is designed for recreational cycling, but there is no systematic measure of how attractive a route's surroundings are. We compute a *splendor index* to score and rank links and loops (round trips) on the network. It combines three components, each measured within a 100 m corridor of a route:

- **Land use diversity**: Shannon entropy of land use shares
- **POI diversity**: number of point-of-interest categories
- **Landscape attractiveness**: share-weighted mean of attractiveness values based on land cover preferences from scenicness studies

We apply the index to a pilot area on Lolland-Falster (638 links, 45,218 loops) and test how sensitive the rankings are to the land use diversity measure, the attractiveness values, normalization, weights and the corridor radius.

## Main findings

- The highest-ranked links and loops are mostly coastal. A route's coastal share correlates moderately with its splendor score.
- Land use diversity drives the ranking (Spearman $\rho = 0.91$ for both links and loops). The other two components mainly refine it.
- The rankings hold up when the corridor radius, the attractiveness values and the weights change. They are sensitive to the choice of land use diversity measure, especially for loops.

![Splendor scores of the 638 links in the pilot area](docs/figures/link_score_map_r100.png)

*Splendor scores of the 638 links in the pilot area under the main specification.*

![The four highest-ranked loops that overlap each other by at most 50 %](docs/figures/loop_landuse_top_r100.png)

*The four highest-ranked loops that overlap each other by at most 50 %, with their land use shares.*

## Reproducing the results

### 1. Environment

The environment is managed with [pixi](https://pixi.sh). The lock file currently covers only `osx-arm64`. On other platforms, add yours first with `pixi workspace platform add <platform>`.

```bash
git clone https://github.com/sanderengel/bikenwsplendor
cd bikenwsplendor
pixi install
```

### 2. Input data

#### Network, POIs and loop census

These come from [bikenwloops](https://github.com/mszell/bikenwloops) (Szell, Vybornova & Vierø 2026), with data from [Zenodo](https://zenodo.org/records/19222642). Clone `bikenwloops` to `~/dev/refs/bikenwloops` (the path is set in `src/splendor/paths.py`, change it if you place `bikenwloops` somewhere else) and set up its environment and data as described in its [README](https://github.com/mszell/bikenwloops/blob/main/README.md). 

Then create the pilot area, which consists of Lolland-Falster alone:

1. In `bikenwloops`' `parameters/config.yml`, add a combined study area under `study_area_combined`:
   ```yaml
   study_area_combined:
     # ...
     pilot:
       - lollandfalster
   ```
2. Set `study_area: lollandfalster` and run notebook `00_network_preprocessing`.
3. Set `study_area: pilot` and run notebooks `01_poi_snapping` and `02_loop_generation`.

This produces the two files this repository reads in `bikenwloops`:

```
data/processed/pilot/network_preprocessed.xz
data/processed/pilot/loopcensus_30_maxlength40000.pkl
```

#### Land use

We use [Basemap05](https://envs.au.dk/en/research-areas/society-environment-and-resources/land-use-and-gis/basemap) (Levin 2025) for land use data, which is a land use and land cover map of Denmark from DCE, Aarhus University. Download the public GeoTIFF version and place `lu_01_2024.tif` and its `.vat.dbf` in:

```
data/raw/basemap_05_public_geotif/
```

#### Optional

`notebooks/data/landuse_polygons.ipynb` compares Basemap05 with RIDA land use polygons. It needs [bike-node-planner-data-denmark](https://github.com/anastassiavybornova/bike-node-planner-data-denmark) at `~/dev/refs/bike-node-planner-data-denmark`.

This isn't necessary to reproduce our results.

### 3. Run the pipeline

```bash
pixi run full
```

This runs the tests first, then:

1. `export-network`: exports the network to `data/interim/pilot/network.gpkg`
2. `clip-basemap`: clips the land use raster to the pilot area
3. `generate-loops`, `validate-loops`: generate the loop census and check it against bikenwloops
4. `link-landuse`, `loop-landuse`: land use shares in each route's corridor
5. `link-components`, `loop-components`: the three components
6. `loop-attributes`: loop attributes
7. `link-score`, `loop-score`: splendor scores, rank summaries and rank correlations

`pixi run links` and `pixi run loops` run each level on its own. Results are written to `data/processed/pilot/links/` and `data/processed/pilot/loops/`.

All modeling parameters (corridor radius, attractiveness values, weights, normalization, main specification) are in `src/splendor/config.py`. For the corridor-radius sensitivity analysis, set `CORRIDOR_RADIUS` to 50 and to 200 and rerun the pipeline each time.

### 4. Notebooks

```bash
pixi run lab
```

The notebooks in `notebooks/` contain the analyses and figures and write plots to `plots/pilot/`.

## Repository structure

```
├── src/splendor/        Python package
│   ├── components/      Land use diversity, POI diversity, attractiveness
│   ├── composite/       Normalization, aggregation, sensitivity analysis
│   ├── landuse/         Corridors, raster handling, land use shares and types
│   ├── loops/           Loop census, geometry, selection, attributes
│   ├── plotting/        Maps and charts
│   ├── config.py        Modeling parameters
│   └── paths.py         File paths
├── scripts/             Pipeline steps (run via pixi tasks)
│   ├── common/          Network export, basemap clipping
│   ├── links/
│   └── loops/           (census/ generates and validates the loop census)
├── notebooks/           Analyses by topic: data, corridors, components, scores
├── tests/               pytest tests, mirroring src/splendor
├── docs/figures/        Figures used in this README
├── qgis/                QGIS project and styles for the pilot area
├── data/                (not tracked) raw, interim, processed, exp
├── plots/               (not tracked)
└── pyproject.toml       Package, dependencies and pixi tasks
```

## Acknowledgments

Supervised by Michael Szell (IT University of Copenhagen). Network, POI and loop census code and data: Szell, Vybornova & Vierø (2026).