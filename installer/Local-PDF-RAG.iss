#ifndef AppVersion
  #define AppVersion "2.1.1"
#endif

[Setup]
AppId={{8F5E3A2B-4C7D-4E91-9A63-1B2C3D4E5F60}
AppName=Local-PDF-RAG
AppVersion={#AppVersion}
AppVerName=Local-PDF-RAG {#AppVersion}
AppPublisher=lilbordyyy
AppPublisherURL=https://github.com/lilbordyyy/Local-PDF-RAG
AppSupportURL=https://github.com/lilbordyyy/Local-PDF-RAG/issues
AppUpdatesURL=https://github.com/lilbordyyy/Local-PDF-RAG/releases
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Local-PDF-RAG
DefaultGroupName=Local-PDF-RAG
DisableProgramGroupPage=yes
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=Local-PDF-RAG-v{#AppVersion}-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Local-PDF-RAG
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\app.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\uv.lock"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.python-version"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\install.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\run.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\uninstall.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.streamlit\*"; DestDir: "{app}\.streamlit"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\config\profiles.json"; DestDir: "{app}\config"; Flags: ignoreversion
Source: "..\scripts\*"; DestDir: "{app}\scripts"; Excludes: "__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\src\*"; DestDir: "{app}\src"; Excludes: "__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Local-PDF-RAG\Local-PDF-RAG"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\run.ps1"""; WorkingDir: "{app}"
Name: "{autoprograms}\Local-PDF-RAG\Setup Local-PDF-RAG"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"""; WorkingDir: "{app}"
Name: "{autoprograms}\Local-PDF-RAG\Uninstall Local-PDF-RAG"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Local-PDF-RAG"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\run.ps1"""; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"""; WorkingDir: "{app}"; Description: "Run Local-PDF-RAG first-time setup (installs Python deps and picks your Ollama model)"; Flags: postinstall skipifsilent

[UninstallRun]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\uninstall.ps1"""; WorkingDir: "{app}"; RunOnceId: "LocalPdfRagCleanup"; Flags: waituntilterminated skipifdoesntexist; Check: not UninstallSilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\src\local_pdf_rag\__pycache__"
Type: filesandordirs; Name: "{app}\scripts\__pycache__"
Type: files; Name: "{app}\config\hardware_profile.json"
