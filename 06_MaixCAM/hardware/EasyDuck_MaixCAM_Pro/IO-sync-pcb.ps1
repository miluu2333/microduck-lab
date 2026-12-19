$ErrorActionPreference='Stop'
$e='C:\Users\USER\.local\bin\easyeda.exe'
$w='f8e79d09-41c9-429f-817a-6e5de0111635'
$p='23c5256d99aa8861'
$lib='0819f05c4eef4c71ace90d822a990e87'
$d=$PSScriptRoot
$pre=(Get-Content "$d\PCB-before-external-io.json" -Raw|ConvertFrom-Json).components
$sch=(Get-Content "$d\IO-parent-semantic.json" -Raw|ConvertFrom-Json).result.components
function Assert-Ok($j,$op){ if(!$j.ok){throw "$op $($j.error.message)"} }
$ids=@()
foreach($row in @(@('J1','e69216a0f1d64f67b3c35e5bc74cee9a'),@('J2','8a849e89fbcc43b3bbc24951d674425e'))){
 $old=$pre|Where-Object designator -eq $row[0]; $s=$sch|Where-Object designator -eq $row[0]; $nets=[ordered]@{}; $s.pins|Where-Object net|ForEach-Object{$nets[$_.number]=$_.net}
 if(-not ($s.uniqueId -and $old.primitiveId)){throw 'Schematic or PCB target invalid'}
 $j=& $e pcb lock --window $w --doc $p --ids $old.primitiveId --unlock|ConvertFrom-Json; Assert-Ok $j 'unlock'
 $j=& $e pcb delete --window $w --doc $p --ids $old.primitiveId|ConvertFrom-Json; Assert-Ok $j 'delete'
 $j=& $e pcb add-component --window $w --doc $p --library $lib --uuid $row[1] --designator $row[0] --unique-id $s.uniqueId --x $old.x --y $old.y --rotation $old.rotation --layer $old.layer --nets ($nets|ConvertTo-Json -Compress)|ConvertFrom-Json; Assert-Ok $j 'replace header'; $ids+=$j.result.primitiveId
 "$($row[0]) $($j.result.primitiveId)"
}
$j=& $e pcb lock --window $w --doc $p --ids ($ids -join ',')|ConvertFrom-Json; Assert-Ok $j 'restore locks'
$placed=(Get-Content "$d\PCB-external-placement-initial.json" -Raw|ConvertFrom-Json).components
foreach($row in @(@('J12',31.1,9.65,0),@('J13',44.5,18,90),@('J14',28.6,27,270),@('C5',39,10,0),@('C6',44,10,0),@('C7',40.7,12.65,0),@('C8',36.4,12.8,0))){
 $known=$placed|Where-Object designator -eq $row[0]
 $patch=@{x=[math]::Round($row[1]/.0254,4);y=[math]::Round($row[2]/.0254,4);rotation=$row[3]}|ConvertTo-Json -Compress
 $j=& $e pcb modify --window $w --doc $p --id $known.primitiveId --patch $patch|ConvertFrom-Json; Assert-Ok $j $row[0]
 "$($row[0]) moved"
}
& $e pcb save --window $w --doc $p
& $e doc reload $p --window $w
& $e pcb dump --window $w --doc $p --include-copper --out "$d\PCB-external-io-readback.json"
