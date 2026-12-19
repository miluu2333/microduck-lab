# Synthetic Mandarin fixtures; keep the entire third voice out of training.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
$format=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,'Sixteen','Mono')
$root=Join-Path $PSScriptRoot 'fixtures/commands_v1'; [void](New-Item $root -ItemType Directory -Force)
$phrases=[ordered]@{red_marker=@('寻找红色标志','找红色标志');stop=@('停止','停止探索');status=@('查询状态','报告状态');reject=@('不要找红色标志','今天下雨','不要停止探索','检查蓝色标志','如果我说停止怎么办','取消寻找红色标志','我要回家','不要查询状态','请解释寻找红色标志','你找到红色标志了吗')}
$rows=@();try {foreach ($speaker in @('Huihui Desktop','Kangkang','Yaoyao')) {
 $voice.SelectVoice("Microsoft $speaker");$split=if($speaker -eq 'Yaoyao'){'test'}else{'train'}
 foreach($label in $phrases.Keys){$i=0;foreach($text in $phrases[$label]){foreach($rate in $(if($label -eq 'reject'){@(0)}else{@(-3,-1,0,1,3)})){
 $file="${speaker}_${label}_${i}_${rate}.wav".Replace(' ','_');$voice.Rate=$rate;$voice.SetOutputToWaveFile((Join-Path $root $file),$format);$voice.Speak($text);$voice.SetOutputToNull()
 $rows+= [ordered]@{file=$file;speaker=$speaker;split=$split;rate=$rate;text=$text;label=$label}
 };$i++}}
}}finally{$voice.Dispose()};$rows | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $root 'manifest.json')
