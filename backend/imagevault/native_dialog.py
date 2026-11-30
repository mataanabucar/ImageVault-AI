"""Native Windows folder picker (lead-owned, R-A10).

The backend runs on the user's own PC (127.0.0.1 only), so it can show the modern Windows
IFileOpenDialog (FOS_PICKFOLDERS | FOS_ALLOWMULTISELECT) on the desktop. It runs in a
short-lived PowerShell STA subprocess so COM/UI never touches the server threads.
The dialog only *returns paths*; it never opens, creates or modifies files.
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys

_PS = r'''
$ErrorActionPreference = "Stop"
Add-Type -ReferencedAssemblies System.Windows.Forms -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Windows.Forms;
public static class IVPicker {
  [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")] class FileOpenDialogRCW {}
  [ComImport, Guid("d57c7288-d4ad-4768-be02-9d969532d960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IFileOpenDialog {
    [PreserveSig] int Show(IntPtr hwnd);
    void SetFileTypes(); void SetFileTypeIndex(); void GetFileTypeIndex(); void Advise(); void Unadvise();
    void SetOptions(uint fos); void GetOptions(out uint fos);
    void SetDefaultFolder(IShellItem psi); void SetFolder(IShellItem psi);
    void GetFolder(); void GetCurrentSelection(); void SetFileName(); void GetFileName();
    void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string t);
    void SetOkButtonLabel(); void SetFileNameLabel(); void GetResult(out IShellItem psi);
    void AddPlace(); void SetDefaultExtension(); void Close(); void SetClientGuid(); void ClearClientData(); void SetFilter();
    void GetResults(out IShellItemArray ppenum); void GetSelectedItems();
  }
  [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IShellItem { void BindToHandler(); void GetParent(); void GetDisplayName(uint sigdn, [MarshalAs(UnmanagedType.LPWStr)] out string name); void GetAttributes(); void Compare(); }
  [ComImport, Guid("b63ea76d-1f85-456f-a19c-48159efa858b"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IShellItemArray { void BindToHandler(); void GetPropertyStore(); void GetPropertyDescriptionList(); void GetAttributes(); void GetCount(out uint n); void GetItemAt(uint i, out IShellItem psi); void EnumItems(); }
  [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = false)]
  static extern void SHCreateItemFromParsingName(string path, IntPtr pbc, [MarshalAs(UnmanagedType.LPStruct)] Guid riid, out IShellItem item);
  public static string[] Pick(bool multi, string initial, string title) {
    var owner = new Form(); owner.TopMost = true; owner.ShowInTaskbar = false; owner.Opacity = 0;
    owner.StartPosition = FormStartPosition.CenterScreen; owner.Show(); owner.Activate();
    var dlg = (IFileOpenDialog)new FileOpenDialogRCW();
    uint FOS_PICKFOLDERS = 0x20, FOS_FORCEFILESYSTEM = 0x40, FOS_ALLOWMULTISELECT = 0x200, FOS_PATHMUSTEXIST = 0x800;
    dlg.SetOptions(FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | (multi ? FOS_ALLOWMULTISELECT : 0));
    dlg.SetTitle(title);
    if (!String.IsNullOrEmpty(initial)) { try { IShellItem f; SHCreateItemFromParsingName(initial, IntPtr.Zero, typeof(IShellItem).GUID, out f); dlg.SetFolder(f); } catch {} }
    var res = new List<string>();
    int hr = dlg.Show(owner.Handle);
    if (hr == 0) {
      IShellItemArray arr; dlg.GetResults(out arr); uint n; arr.GetCount(out n);
      for (uint i = 0; i < n; i++) { IShellItem it; arr.GetItemAt(i, out it); string p; it.GetDisplayName(0x80058000, out p); res.Add(p); }
    }
    owner.Close();
    return res.ToArray();
  }
}
"@
$a = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:IV_ARGS)) | ConvertFrom-Json
$r = [IVPicker]::Pick([bool]$a.multiple, [string]$a.initial, [string]$a.title)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
ConvertTo-Json -InputObject @($r) -Compress
'''


class PickerUnavailable(RuntimeError):
    pass


def pick_folders(multiple: bool = True, initial: str | None = None,
                 title: str = "Select source folders for ImageVault AI", timeout: float = 900) -> list[str]:
    if sys.platform != "win32":
        raise PickerUnavailable("Native folder picker is only available on Windows")
    import os
    args = base64.b64encode(json.dumps({"multiple": multiple, "initial": initial or "", "title": title}).encode()).decode()
    env = dict(os.environ, IV_ARGS=args)
    try:
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass",
                            "-Command", _PS], capture_output=True, timeout=timeout, env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise PickerUnavailable("Folder picker timed out")
    out = p.stdout.decode("utf-8", "replace").strip().splitlines()
    if p.returncode != 0 or not out:
        raise PickerUnavailable(p.stderr.decode("utf-8", "replace")[-500:] or "picker failed")
    val = json.loads(out[-1])
    return [v for v in (val if isinstance(val, list) else [val]) if v]
