# nisar-pipeline

Self-hosted pipeline and API for NISAR radar imagery: it ingests L2 GCOV (backscatter) and L2 GUNW (unwrapped displacement pairs) granules from the Alaska Satellite Facility, crops them to a configurable area of interest, and serves pre-rendered tiles plus dynamic crops over HTTP.

Born out of the NASA ARSET NISAR training, and defaulting to an area of interest around Sevilla, Valle del Cauca, Colombia, a region that felt the August 2026 earthquake and where ground displacement analysis has direct practical value. Released as free software so other territories can watch their own ground move. See the AGPL-3.0 license for terms.

## About NISAR and L-band

NISAR (NASA-ISRO Synthetic Aperture Radar) is a joint NASA and ISRO mission launched in July 2025, and the first radar satellite observing Earth in two bands simultaneously. This pipeline consumes the L-band products: a ~24 cm radar wavelength that penetrates clouds, works day and night, and passes through vegetation canopies, which makes it well suited to measuring ground deformation in vegetated tropical terrain where optical satellites are often blinded or confused.

The mission orbits on a 12-day repeat cycle, so the same ground is revisited roughly twice a month, and consecutive passes are combined into interferograms: the difference between two radar snapshots tells you how far the ground moved in between, down to centimeters.

**Coverage caveat:** NISAR is designed to observe nearly all land surfaces systematically, but usable products are not evenly distributed. Displacement pairs depend on coherence between passes, which degrades in dense vegetation, steep slopes, snow, or rapidly changing surfaces, and the archive is still young and uneven by region. Expect gaps: an area of interest may return few usable pairs even though the satellite passed over it. Check what exists for your region before building on this pipeline.

## Features

- Scheduled ingest of GCOV and GUNW granules on an interval you control
- Automatic cropping to your area of interest, warped to EPSG:4326, stored as cloud-optimized GeoTIFFs
- Quantile-styled PNG rendering with configurable classes and trim
- Dynamic crop endpoint: request any bounding box, get a styled PNG in milliseconds
- Local-only admin GUI for changing the area of interest without editing files
- Runs anywhere Docker runs; all data stays on your machine

## Quickstart

Requirements: Docker and Docker Compose, plus a free NASA Earthdata Login account at urs.earthdata.nasa.gov.

1. Clone this repository and enter it:

   git clone https://github.com/alegratis/nisar-pipeline.git
   cd nisar-pipeline

2. Create your configuration and credentials:

   cp .env.example .env
   mkdir -p secrets
   cp secrets/netrc.example secrets/netrc
   Edit secrets/netrc and replace USERNAME and PASSWORD with your Earthdata credentials.
   chmod 600 secrets/netrc
   Edit .env to set your area of interest (AOI_BBOX) and schedule.

3. Build and start:

   docker compose up -d --build

4. Confirm it is alive:

   curl http://localhost:8417/health

## Admin GUI

The admin interface changes the area of interest at runtime and triggers re-ingest runs. It is protected by a local-only guard: routes under /admin answer only to connections originating from the host itself, including SSH tunnels into the machine. Requests from any other network source receive 403. There is no password by design, because nothing external can reach the interface.

To reach it from your own computer, tunnel into the server:

   ssh -L 8417:127.0.0.1:8417 USER@SERVER

Then open http://localhost:8417/admin/ in your browser. Draw a box on the map, review the numbers, save. Saved configuration survives container restarts. Two run buttons: a light run processes new granules against the current configuration, and a full run wipes state and outputs, then re-downloads everything against the saved box.

## API

Public endpoints, no authentication:

| Endpoint | Purpose |
| --- | --- |
| GET /health | liveness probe |
| GET /status | ingest state and statistics |
| GET /manifest | full scene manifest as JSON |
| GET /scenes | GCOV scene list, newest first |
| GET /scene/{id}/crop | dynamic crop of a GCOV scene, params: bbox, width, classes, trim |
| GET /gunw/scenes | GUNW pair list, newest first |
| GET /gunw/scene/{id}/crop | dynamic crop of a displacement pair, same params |

Pre-rendered outputs are also served as static files under /tiles.

Admin endpoints, local-only:

| Endpoint | Purpose |
| --- | --- |
| GET /admin/ | the GUI page |
| GET /admin/aoi | current area of interest |
| POST /admin/aoi | save a new area of interest (JSON body: west, south, east, north) |
| POST /admin/reingest | trigger an ingest run now, add ?full=true to wipe and re-download |

## Data and file layout

Everything the pipeline produces lives in the data directory mounted into the container:

- data/public/cogs and data/public/pngs: GCOV outputs
- data/public/gunw: displacement pair outputs
- data/state.json and data/gunw_state.json: ingest bookkeeping
- data/public/manifest.json and gunw_manifest.json: served catalogs
- data/admin_config.json: saved admin configuration, written by the GUI

Deleting the state files, manifests and output folders resets the pipeline completely; the next run re-downloads against the current configuration. The admin full-run button does exactly that for you.

## Troubleshooting

- Container exits immediately after start: run docker logs nisar-app. Missing Earthdata credentials usually show as an authentication error during the first ingest.
- Admin page unreachable through an SSH tunnel: forward to 127.0.0.1 explicitly (ssh -L 8417:127.0.0.1:8417) so no hostname resolution happens on the server side.
- A scene crop returns 204: the area has no finite radar pixels in that scene; try a neighboring scene or widen the box slightly.
- Ingest failures are logged to data/last_traceback.txt and data/last_gunw_traceback.txt; admin-triggered runs write data/last_admin_traceback.txt.

## License

AGPL-3.0. The full text is in the LICENSE file.

## Support

The pipeline is free and stays free (AGPL-3.0). If it saved you a week of building,
you can buy me a coffee here:

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/N7N12CD5WZ)
