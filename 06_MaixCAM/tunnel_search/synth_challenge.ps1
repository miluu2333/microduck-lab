# Additional phrases unused by the candidate fit. Do not tune against these files.
$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Speech
$v=New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,'Sixteen','Mono');$dir=Join-Path $PSScriptRoot 'fixtures/challenge_v1';[void](New-Item $dir -ItemType Directory -Force)
$texts=@('停止以后再找红色标志','请不要寻找红色标志','寻找红色标志是什么意思','停止了吗','查询动态','寻找蓝色标志','找红色纸','不要停止','查询状态之前先别动','重复一遍停止探索','请勿寻找红色标志','寻找黄色标志','前进十米','今天天气不错','停止播放音乐','报告生态','找红色标志了吗','不许动','找红色帽子','寻找红字标志');$rows=@();try {$v.SelectVoice('Microsoft Yaoyao');$i=0;foreach($s in $texts){$file="challenge_$i.wav";$v.SetOutputToWaveFile((Join-Path $dir $file),$fmt);$v.Speak($s);$v.SetOutputToNull();$rows+=@{file=$file;text=$s;label='reject'};$i++}}finally{$v.Dispose()};$rows|ConvertTo-Json|Set-Content -Encoding utf8 (Join-Path $dir 'manifest.json')
