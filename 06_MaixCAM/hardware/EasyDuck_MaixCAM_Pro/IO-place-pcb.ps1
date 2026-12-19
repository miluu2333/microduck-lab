$ErrorActionPreference = 'Stop'
$e='C:\Users\USER\.local\bin\easyeda.exe'
$w='f8e79d09-41c9-429f-817a-6e5de0111635'
$p='23c5256d99aa8861'
$lib='0819f05c4eef4c71ace90d822a990e87'
$d=$PSScriptRoot
$src=(Get-Content "$d\IO-external-semantic.json" -Raw|ConvertFrom-Json).result.components
$parts=@(
  @('J10','8a849e89fbcc43b3bbc24951d674425e',31,42,0),
  @('J11','a3175bda6b8e4356bd61712b8d3258f8',43.8,40.5,0),
  @('J12','26c3475ebdeb4f13b0320d3bcc0d262d',31,8.7,0),
  @('J13','992f177705e242b185d44ec488ed83e0',45,11.6,90),
  @('J14','992f177705e242b185d44ec488ed83e0',31,25.9,0),
  @('U3','403565c658744ae69f64b217c610fa7e',32,15.6,0),
  @('R5','fc38f436091b49a696be03a7955956ed',43.1,35.9,0),
  @('R6','fc38f436091b49a696be03a7955956ed',43.1,33.7,0),
  @('R7','7696e5ef97934e7985ae08c81ed833f2',32,20.4,0),
  @('C5','5ba2c29884d34abf94f7673e638ea610',38.4,12.5,90),
  @('C6','5ba2c29884d34abf94f7673e638ea610',41.3,12.5,90),
  @('C7','5ba2c29884d34abf94f7673e638ea610',41.3,17.2,90),
  @('C8','96b39256cc3f4d80bd3b503deb4f3328',36.3,16.5,90),
  @('C9','8c1f4a9e9d204b148b36ce719c891bd1',26.9,14.5,90)
)
foreach($row in $parts){
  $name=$row[0]
  $item=$src | Where-Object designator -eq $name
  if(!$item.uniqueId){throw "No confirmed schematic twin $name"}
  $nets=[ordered]@{}
  $item.pins | Where-Object net | ForEach-Object { $nets[$_.number]=$_.net }
  $netArg=$nets|ConvertTo-Json -Compress
  $x=[math]::Round($row[2]/.0254,4)
  $y=[math]::Round($row[3]/.0254,4)
  $r=& $e pcb add-component --window $w --doc $p --library $lib --uuid $row[1] --designator $name --unique-id $item.uniqueId --x $x --y $y --rotation $row[4] --nets $netArg | ConvertFrom-Json
  if(!$r.ok){throw "$name $($r.error.message)"}; "$name $($r.result.primitiveId) $($r.result.boundPadCount)"
}
& $e pcb save --window $w --doc $p | Select-Object -Last 12
& $e pcb dump --window $w --doc $p --out "$d\PCB-external-placement-initial.json" --no-rules
