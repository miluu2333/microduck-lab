# Write base64 WAV records to the invoking Python process. No audio device is opened.
$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$jobs = [Console]::In.ReadToEnd() | ConvertFrom-Json
$tts = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $tts.SetOutputToNull()
    $voices = $tts.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' } |
              ForEach-Object { $_.VoiceInfo.Name }
    foreach ($job in $jobs) {
        if ($job.voice -notin $voices) {
            throw "Missing installed zh-CN TTS voice: $($job.voice)"
        }
        $tts.SelectVoice($job.voice)
        $tts.Rate = [int]$job.rate
        $buffer = [System.IO.MemoryStream]::new()
        try {
            $tts.SetOutputToWaveStream($buffer)
            $tts.Speak([string]$job.text)
            $tts.SetOutputToNull()
            [Console]::WriteLine([Convert]::ToBase64String($buffer.ToArray()))
        } finally {
            $buffer.Dispose()
        }
    }
} finally {
    $tts.Dispose()
}

