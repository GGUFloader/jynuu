# Opens the app in the default browser once its health endpoint answers.
#
# launch.bat starts this hidden before the server, so a cold `cargo run` (which
# can compile for minutes) still lands on a page that is ready instead of a
# connection error. It gives up after -TimeoutSeconds and exits quietly.

param(
    [int]$Port = 8731,
    [int]$TimeoutSeconds = 1800
)

$url = "http://127.0.0.1:$Port"
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)

while ((Get-Date) -lt $deadline) {
    try {
        $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 2 -ErrorAction Stop
        if ($health.ok) {
            Start-Process $url
            exit 0
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

exit 1
