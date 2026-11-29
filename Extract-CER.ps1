param (
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateScript({ Test-Path $_ -PathType Leaf })]
    [string]$InputFile,

    [Parameter(Mandatory = $false, Position = 1)]
    [string]$OutputFile
)

# Default to the same filename with a .csv extension if no output path is given
if (-not $OutputFile) {
    $OutputFile = [System.IO.Path]::ChangeExtension((Resolve-Path $InputFile).Path, ".csv")
}

$pattern = "Epoch\s+(\d+),\s+global step\s+\d+:\s+'val/CER'\s+reached\s+([\d.]+)"

$results = @(
    Select-String -Path $InputFile -Pattern $pattern -AllMatches | ForEach-Object {
        foreach ($match in $_.Matches) {
            [PSCustomObject]@{
                Epoch = [int]$match.Groups[1].Value
                CER   = [double]$match.Groups[2].Value
            }
        }
    }
)

if ($results.Count -eq 0) {
    Write-Warning "No matching val/CER entries found in $InputFile."
    exit
}

$results | Export-Csv -Path $OutputFile
Write-Host "Saved $($results.Count) entries to $OutputFile"