# Hosted deployment (browser webcam)

The hosted mode is intended for a controlled academic demo or pilot. It changes camera input from a webcam attached to the Python host to the authenticated operator's browser camera. The browser captures a JPEG frame, sends it to Flask over HTTPS, and receives the annotated frame from the existing YuNet/SFace recognition pipeline. Attendance matching and database writes remain server-side.

## Deploy with Render

1. Merge the online-camera deployment changes into the repository's `main` branch.
2. Sign in to [Render](https://render.com/), choose **New → Blueprint**, and connect this GitHub repository. Render reads the root `render.yaml` and provisions the Python web service and a 1 GB persistent disk in Singapore.
3. Before creating the service, provide the three secret environment values requested by the Blueprint:
   - `SA_ADMIN_USERNAME`: choose a non-default administrator name.
   - `SA_ADMIN_PASSWORD`: use a unique password with at least 16 characters.
   - `SA_SECRET_KEY`: generate a separate random key, for example with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
4. Create the Blueprint and wait for the build and deploy to finish. The build installs the Python dependencies and downloads the checked YuNet and SFace model files. Render assigns the public `https://….onrender.com` address.
5. Open that HTTPS address, sign in, create a student record, and enroll face samples. For a live lecture, open its page and click **Enable camera**; allow browser camera access. Keep that tab open while taking attendance.

The manifest chooses Render's Standard compute plan (1 CPU / 2 GB RAM) and a 1 GB persistent disk. The disk is mounted at `/var/data`; the app stores its SQLite database, settings, backups, and enrolled face images there. Model files are downloaded during each build and are not stored on the data disk. Render persistent disks require a paid service and a disk-backed service runs as a single instance; this project uses SQLite and is not configured for horizontal scaling.

## Environment settings

The Blueprint sets these non-secret values:

| Variable | Value | Purpose |
|---|---|---|
| `SA_BROWSER_CAMERA` | `1` | Use frames sent from the browser; do not open a webcam on the cloud host. |
| `SA_REQUIRE_AUTH` | `1` | Require administrator sign-in for all application pages and APIs. |
| `SA_DATA_DIR` | `/var/data` | Keep app data on the persistent disk. |

The three administrator values are entered as secret Blueprint values and are never committed to Git.

## Important operating and privacy notes

- This is a **single-administrator** setup, not a multi-user institutional system. There are no lecturer/student roles, MFA, SSO, or per-course permissions. Do not publish the URL for unrestricted use.
- The signed-in operator's browser camera is used for attendance and enrollment. A cloud server cannot access a visitor's physical webcam directly. Camera access requires a secure HTTPS origin and explicit browser permission.
- Camera frames are sent to the hosted server for processing. Enrollment stores face embeddings and aligned face crops; automatic dataset updates can also add a face sample after a confident match. These are biometric data. Obtain informed consent and institutional approval before enrolling real students, limit access to trusted operators, and delete biometric samples when they are no longer required.
- The optional head-movement liveness check is basic and is **not** robust anti-spoofing. Recognition may be wrong; review attendance records and provide a correction process rather than relying on facial recognition alone for consequential decisions.
- Keep regular database backups. A persistent disk protects data across restarts/redeploys, but it is not a substitute for tested off-site backups.
- Do not use a free ephemeral web service for real attendance records: files written to its local filesystem can be lost on restarts, redeploys, or idle spin-downs.

For the local desktop workflow, leave `SA_BROWSER_CAMERA` and `SA_REQUIRE_AUTH` unset. The existing `start.bat` / `start.sh` workflow continues to use a webcam attached to the computer running the app.
