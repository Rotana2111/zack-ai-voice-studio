; =============================================================================
; Inno Setup 6 Installer Script — ZACK AI VOICE STUDIO v2.0.0 (Windows 64-bit)
; Output: ZACK_AI_VOICE_STUDIO_SETUP.exe
; Default Install Dir: C:\Program Files\ZACK AI VOICE STUDIO\
; User data (Projects, Exports, VoiceLibrary, Config, Logs) stored safely in:
;   %LOCALAPPDATA%\ZACK AI VOICE STUDIO\
; =============================================================================

#define MyAppName "ZACK AI VOICE STUDIO"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "Zack Studio"
#define MyAppURL "https://github.com/Rotana2111/zack-ai-voice-studio"
#define MyAppExeName "ZACK_AI_VOICE_STUDIO.exe"

#ifndef BuildEdition
  #define BuildEdition "GPU"
#endif

[Setup]
AppId={{8F9C3A2B-4E12-4F55-9A11-ZACKVOICE200}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v{#MyAppVersion} ({#BuildEdition} Edition)
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={autopf}\ZACK AI VOICE STUDIO
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\release\ZACK_AI_VOICE_STUDIO\Installer
OutputBaseFilename=ZACK_AI_VOICE_STUDIO_SETUP_{#MyAppVersion}_{#BuildEdition}
SetupIconFile=..\app\assets\zack_studio.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} v{#MyAppVersion}
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes
SlicesPerDisk=1
DiskSliceSize=1900000000
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "startmenuicon"; Description: "Create a Start Menu shortcut"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Core standalone application bundle (PyInstaller One-Folder output)
Source: "..\dist\ZACK_AI_VOICE_STUDIO\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Model setup guide (large weights stay external, never embedded in installer)
Source: "..\release\ZACK_AI_VOICE_STUDIO\Models\README_MODELS.txt"; DestDir: "{app}\Models"; Flags: ignoreversion
; Documentation PDFs and README
Source: "..\release\ZACK_AI_VOICE_STUDIO\Documentation\*"; DestDir: "{app}\Documentation"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\CHANGELOG.md"; DestDir: "{app}"; Flags: ignoreversion

[Dirs]
; Ensure Models folder exists; user Projects/Config/Logs live in %LOCALAPPDATA%\ZACK AI VOICE STUDIO
Name: "{app}\Models"; Permissions: users-modify

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: startmenuicon
Name: "{group}\PC Compatibility Checker"; Filename: "{app}\AI-Voice-Studio-PC-Checker.exe"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: startmenuicon
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"; Tasks: startmenuicon
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
var
  ModelsDirPage: TInputDirWizardPage;

procedure InitializeWizard;
begin
  ModelsDirPage := CreateInputDirPage(
    wpSelectTasks,
    'Select AI Models Directory (Optional)',
    'Choose where ZACK AI VOICE STUDIO should store or load local AI voice models (e.g., VoxCPM 2).',
    'Large AI model weights are stored externally so upgrades never overwrite your models. ' +
    'Leave default to store models in your local user-data folder, or select an existing Models folder.',
    False,
    'Models'
  );
  ModelsDirPage.Add('AI Models folder:');
  ModelsDirPage.Values[0] := ExpandConstant('{localappdata}\ZACK AI VOICE STUDIO\Models');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  UserDataDir, ConfigDir, SettingsFile, ModelsPath, EscapedModels, EscapedBase, JsonBody: String;
begin
  if CurStep = ssPostInstall then
  begin
    UserDataDir := ExpandConstant('{localappdata}\ZACK AI VOICE STUDIO');
    ConfigDir := UserDataDir + '\config';
    SettingsFile := ConfigDir + '\settings.json';
    ModelsPath := ModelsDirPage.Values[0];
    ForceDirectories(ConfigDir);
    ForceDirectories(ModelsPath);

    // Preserve existing user settings on upgrade; only write initial model_dir on fresh install
    if not FileExists(SettingsFile) then
    begin
      EscapedBase := UserDataDir;
      StringChangeEx(EscapedBase, '\', '\\', True);
      EscapedModels := ModelsPath;
      StringChangeEx(EscapedModels, '\', '\\', True);
      JsonBody := '{' + #13#10 +
        '  "base_dir": "' + EscapedBase + '",' + #13#10 +
        '  "model_dir": "' + EscapedModels + '"' + #13#10 +
        '}' + #13#10;
      SaveStringToFile(SettingsFile, JsonBody, False);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    UserDataDir := ExpandConstant('{localappdata}\ZACK AI VOICE STUDIO');
    if DirExists(UserDataDir) then
    begin
      // NEVER delete user projects, voice profiles, or models without explicit confirmation!
      if MsgBox(
        'Do you also want to remove your user configuration, projects, voice profiles, and cached files in:' + #13#10 +
        UserDataDir + #13#10#13#10 +
        'Choose NO (recommended) to keep all your projects, generated audio, and AI models.',
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON2
      ) = IDYES then
      begin
        DelTree(UserDataDir, True, True, True);
      end;
    end;
  end;
end;
