# Docker's virtual disk lives on D:, not on the share

Pointing Docker Desktop's WSL disk image at `Z:` fails at mount (`E_ACCESSDENIED`) and enters a restart loop, because WSL2 memory-maps the VHDX and SMB cannot provide block-level access. This was hit once (2026-09-16) and is not fixable. The image is at `D:\Vachuskuv_pruser\DockerDesktopWSL`, costing ~15–40 GB of the 211 GB on `D:`; the disk size cannot be capped on the WSL2 backend, so growth is managed by periodic `docker system prune`.
