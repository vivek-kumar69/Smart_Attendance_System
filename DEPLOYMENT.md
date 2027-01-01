# Free hosted demo (browser webcam)

This configuration uses Render's free Python web-service tier. It gives the application a public HTTPS `onrender.com` URL without a monthly hosting charge, but it is intended for demonstrations and temporary testing only.

## Deploy for free with Render

1. Sign in to [Render](https://render.com/).
2. Choose **New → Blueprint** and connect this GitHub repository on the `main` branch.
3. Render reads the root `render.yaml`. Confirm that the service plan is **Free** before continuing.
4. Enter the three secret values:
   - `SA_ADMIN_USERNAME`: choose a non-default administrator name.
   - `SA_ADMIN_PASSWORD`: use a unique password with at least 16 characters.
   - `SA_SECRET_KEY`: generate a separate random key with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
5. Create the Blueprint and wait for the service to build and deploy. Render assigns the service a public HTTPS address such as `https://smart-attendance-system.onrender.com` (the exact hostname is assigned by Render).
6. Sign in, create test student records, enroll consented demo faces, then open a lecture and click **Enable camera**. Allow the browser to use the webcam and keep the lecture tab open during the demo.

## Free-tier limitations — read before using real student data

- Render Free web services have 512 MB RAM and 750 free instance hours per workspace per month. They spin down after 15 minutes without inbound traffic; the next visit can take about a minute to wake the service.
- The free filesystem is ephemeral. This blueprint writes the SQLite database, settings, face images and backups under `/tmp/attendance-data`; these files can disappear whenever the service restarts, redeploys or spins down. Do not enter real attendance records or irreplaceable biometric data.
- Render can restart free services at any time. There is no persistent disk on the free tier.
- The OpenCV YuNet/SFace pipeline may be slow or exceed the free service's memory limit under some loads. The successful GitHub unit tests do not guarantee that the hosted service will fit within the free runtime's memory budget. Test the actual deploy before presenting it.
- Free hosting is suitable for a temporary class/project demo using sample data. It is not suitable for official attendance, production use, or records that must be retained.

## Environment variables

The Blueprint sets:

| Variable | Value | Purpose |
|---|---|---|
| `SA_BROWSER_CAMERA` | `1` | Use the signed-in operator's browser camera, not a webcam attached to the cloud host. |
| `SA_REQUIRE_AUTH` | `1` | Require single-administrator sign-in for pages and APIs. |
| `SA_DATA_DIR` | `/tmp/attendance-data` | Temporary data location; it is not persistent on Render Free. |

The following values are requested as secrets and are not committed to Git:

- `SA_ADMIN_USERNAME`
- `SA_ADMIN_PASSWORD`
- `SA_SECRET_KEY`

## Privacy and operating notes

- This is a **single-administrator** demo, not a multi-user institutional system. It does not provide lecturer/student roles, MFA, SSO or institution-level access controls. Keep the URL private and share it only with trusted testers.
- The operator's browser camera sends frames to the hosted server for recognition over HTTPS. The administrator must explicitly allow camera permission.
- Enrollment stores facial embeddings and aligned face crops. Automatic dataset updates may also add a sample after a confident match. Obtain informed consent and institutional approval before collecting any real biometric data.
- The optional head-movement liveness check is basic and is not robust anti-spoofing. Face recognition can make mistakes; review results and provide a correction method.
- Never use this free deployment for official attendance. For retained records, you need a paid persistent-storage design or a separately configured managed database and biometric object storage.

For the local desktop workflow, leave `SA_BROWSER_CAMERA` and `SA_REQUIRE_AUTH` unset. The existing `start.bat` / `start.sh` workflow continues to use the webcam attached to the computer running the app.
