# The Training Container never touches Z:; no credentials are stored anywhere

The Docker WSL VM cannot see mapped network drives, so giving the container the Raw Data would require mounting the share from inside Linux. All such routes were rejected: **CIFS mount** needs the domain password in plaintext; **Kerberos CIFS** (`sec=krb5`) needs a domain-joined Linux host and keytab, likely IT involvement; **WSL `drvfs` UNC mount** is credential-free but only works in a normal WSL distro, not reliably in Docker Desktop's VM. Instead the split is: Windows does all `Z:` access with its existing session, the container bind-mounts `D:\Vachuskuv_pruser\RSNA` only.

**Consequences**: no secret stored on disk; training reads at local-disk speed; anything the container needs must first be materialised on `D:` by the Prep Env. A `Z:` path given to Docker mounts an empty directory silently, so it must never be attempted.
