"""Private diagnostic binaries. No trace code is enabled in production builds."""
from pathlib import Path
import subprocess
from scripts.fidelity_control import HOME, ROOT, device, bundle, tools, key, q, WIDTHS


def binary(probe=False):
    from scripts.run_universal_overlay import COMPILER, SOURCES, overlay_compile_command
    source=ROOT/"native"/("distill_profile.cpp" if probe else "universal_hexagon_overlay.cpp")
    deps=[*SOURCES,source,ROOT/"native/teacher_v35_unified_bench.cpp",Path(__file__)]
    home=HOME/"bin"/key([q.digest(p) for p in deps])[:20]
    home.mkdir(parents=True,exist_ok=True)
    exe=home/(source.stem+".exe")
    if not exe.is_file():
        cmd=overlay_compile_command(COMPILER,source,exe)
        cmd.insert(1,"-DHEXEN_FIDELITY")
        subprocess.run(cmd,cwd=ROOT,check=True)
    return exe


def profile():
    exe=binary(True)
    env=tools()[1]
    for width in (512,640,384,320,448):
        for f in "ab":
            for detail in (True,False):
                path=HOME/"cliff"/f"{f}{width}-{'detail' if detail else 'basic'}.json"
                with device():
                    p=subprocess.run([exe,bundle(f),f"g_{width}",str(3 if detail else 10),path,
                                      *(["--detail"] if detail else [])],cwd=ROOT,env=env,
                                     capture_output=True,timeout=180)
                print(path.name,p.returncode,p.stderr[-240:] if p.returncode else len(q.read(path)["runs"][0]["events"]),flush=True)


if __name__=="__main__":
    profile()
    print(binary().name)
