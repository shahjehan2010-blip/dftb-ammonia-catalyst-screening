"""Generate 8 natural-sounding narration segments (~5:00 total) using en-US-AndrewMultilingualNeural."""
import asyncio
import json
import subprocess
from pathlib import Path

AUDIO_DIR = Path("/home/antigravity/ammonia_dftb/video/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SCENES = [
    {
        "id": "scene1_intro",
        "title": "Introduction",
        "text": (
            "Welcome to the Thermal-Fluid Systems Lab at PIEAS. "
            "This presentation was developed by Syed Shah Jehan Gillani. "
            "Over the next five minutes, we'll walk through how D-F-T-B plus helps us rapidly screen catalysts "
            "and compute activation energy barriers for ammonia synthesis. "
            "We'll compare iron one-zero-zero and copper one-zero-zero using live atomic animations, "
            "CI-NEB energy hills, and the Bronsted-Evans-Polanyi scaling relation."
        ),
    },
    {
        "id": "scene2_why_dftb",
        "title": "Why Ammonia Synthesis & DFTB+",
        "text": (
            "The Haber-Bosch process combines nitrogen and hydrogen to form ammonia: "
            "one N-2 molecule plus three H-2 molecules yield two N-H-3 molecules. "
            "Although the reaction is exothermic, it's very slow without a catalyst because the nitrogen triple bond is extraordinarily strong. "
            "On metal surfaces, the rate-determining step is breaking that triple bond into two adsorbed nitrogen atoms. "
            "Full density functional theory captures this well, but screening dozens of metals gets expensive fast. "
            "D-F-T-B plus solves that bottleneck by using Slater-Koster tables or G-F-N-1 x-T-B, "
            "making it roughly one hundred to one thousand times faster—ideal for rapid catalyst screening."
        ),
    },
    {
        "id": "scene3_workflow_endpoints",
        "title": "Model Setup & Endpoint Relaxations",
        "text": (
            "Here's how we set up the simulation step by step. "
            "For iron, nitrogen, and hydrogen, we combine the trans-3-d and mio Slater-Koster parameter sets. "
            "For copper, because mat-sci zero-three doesn't include the copper-nitrogen pair, we use G-F-N-1 x-T-B, "
            "which is built right into D-F-T-B plus twenty-four point one. "
            "We first validate our setup on gas-phase molecules, and the bond lengths match experiment closely: "
            "N-2 at one point one one angstroms, H-2 at zero point seven four, and N-H-3 at one point zero two angstroms. "
            "Next, we build a two-by-two-by-three catalyst slab, fix the bottom layer to represent the bulk metal, "
            "and relax both the initial adsorbed N-2 state and the final dissociated two-N state."
        ),
    },
    {
        "id": "scene4_cineb_method",
        "title": "How We Draw the Activation Energy Hill (CI-NEB)",
        "text": (
            "A single geometry optimization only rolls downhill into the nearest valley, so it can't show us the barrier. "
            "To draw the full activation energy hill, we combine D-F-T-B plus forces with the Climbing-Image Nudged Elastic Band method, or CI-NEB. "
            "We place several intermediate atomic snapshots between the reactants and products. "
            "Virtual springs keep those images evenly spaced along the pathway, while perpendicular forces gently relax the chain into the lowest-energy pass. "
            "Once it settles, climbing-image mode pushes the highest-energy snapshot straight uphill to the exact transition state. "
            "From there, forward activation energy is simply the transition state energy minus the initial state energy, "
            "and we plot the path with a smooth monotone spline."
        ),
    },
    {
        "id": "scene5_fe_animation",
        "title": "Live Animation: N2 Dissociation on Fe(100)",
        "text": (
            "Let's watch our converged seven-image CI-NEB pathway on iron one-zero-zero. "
            "On the left is the side view, in the center is the top view, and on the right the marker tracks the energy hill live. "
            "At the start, N-2 adsorbs strongly at minus one point one zero electron volts. "
            "Because iron's d orbitals donate electron density into the N-2 antibonding orbital, the bond stretches from one point one one to one point one three angstroms. "
            "As the molecule drops toward the surface, the triple bond cleaves rapidly, crossing a late transition state at image five "
            "with a bond distance of two point five three angstroms and a forward barrier of four point five five electron volts. "
            "Finally, both nitrogen atoms settle into adjacent four-fold hollow sites."
        ),
    },
    {
        "id": "scene6_nh3_steps",
        "title": "Sequential NH3 Formation on Fe(100)",
        "text": (
            "Once nitrogen and hydrogen atoms are adsorbed on iron, ammonia builds up in three exothermic hydrogenation steps. "
            "In step A, nitrogen picks up its first hydrogen to form N-H, releasing two point one two electron volts. "
            "In step B, N-H captures a second hydrogen to form N-H-2, releasing one point nine six electron volts. "
            "In step C, N-H-2 binds the third hydrogen to form pyramidal ammonia, releasing one point seven six electron volts "
            "over a preliminary barrier of one point seven eight electron volts. "
            "Desorbing the finished N-H-3 molecule back into the gas phase takes plus two point three two electron volts, "
            "which is why industrial Haber-Bosch reactors operate at high temperatures."
        ),
    },
    {
        "id": "scene7_bep_fe_vs_cu",
        "title": "BEP Scaling & Fe vs Cu Screening",
        "text": (
            "Now here's the key idea that makes catalyst screening so powerful. "
            "Running CI-NEB on every metal takes significant effort. "
            "Fortunately, the Bronsted-Evans-Polanyi scaling relation, known as B-E-P, links the activation energy linearly to the reaction energy: "
            "E-a equals alpha times delta E reaction, plus beta. "
            "Because of B-E-P, you can screen dozens of metals using only fast thermodynamic endpoint relaxations—like delta E reaction or nitrogen binding energy—"
            "and then run expensive CI-NEB only on the very best candidates. "
            "Look at iron one-zero-zero compared with copper one-zero-zero side by side. "
            "Copper has a completely filled three-d-ten shell, so it barely activates N-2—just one point one one angstroms versus one point one three on iron—"
            "and binds it zero point two five electron volts more weakly. "
            "In our check, copper one-zero-zero had a plus zero point nine seven electron volt worse delta E reaction than iron one-zero-zero, "
            "and sure enough, its activation barrier was plus zero point nine eight electron volts higher: five point five three versus four point five five electron volts!"
        ),
    },
    {
        "id": "scene8_outro",
        "title": "Screening Funnel & Takeaways",
        "text": (
            "To wrap up, here is a clean four-stage workflow you can apply to your own catalyst studies. "
            "First, screen dozens of metals quickly using D-F-T-B plus endpoint thermodynamics and B-E-P scaling. "
            "Second, run CI-NEB only on the most promising candidates to map their activation energy hills. "
            "Third, validate top hits with spin-polarized D-F-T. "
            "And fourth, include zero-point energy and entropy to get Gibbs free energy of activation, delta G double dagger, at real operating temperatures. "
            "This project was developed by Syed Shah Jehan Gillani at the Thermal-Fluid Systems Lab, PIEAS. "
            "Thank you for watching."
        ),
    },
]


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return float(out)


async def synth_edge(text: str, out_mp3: Path, voice: str = "en-US-AndrewMultilingualNeural", rate: str = "-2%"):
    import edge_tts
    voices = [voice, "en-US-BrianMultilingualNeural", "en-US-ChristopherNeural"]
    last_err = None
    for attempt in range(4):
        v = voices[min(attempt, len(voices) - 1)] if attempt >= 2 else voice
        try:
            comm = edge_tts.Communicate(text, voice=v, rate=rate)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 10000:
                return v
        except Exception as e:
            last_err = e
            print(f"    Retry {attempt+1} for {out_mp3.name} ({v}): {e}")
            await asyncio.sleep(2.5 * (attempt + 1))
    raise last_err


async def main():
    reuse_ids = {"scene1_intro", "scene2_why_dftb", "scene3_workflow_endpoints"}
    timings = []
    total = 0.0
    for sc in SCENES:
        out_mp3 = AUDIO_DIR / f"{sc['id']}.mp3"
        if sc["id"] in reuse_ids and out_mp3.exists() and out_mp3.stat().st_size > 50000:
            used_voice = "en-US-AndrewMultilingualNeural (cached)"
        else:
            used_voice = await synth_edge(sc["text"], out_mp3, voice="en-US-AndrewMultilingualNeural", rate="-2%")
        dur = ffprobe_duration(out_mp3)
        pad = 0.85
        timings.append({
            "id": sc["id"],
            "title": sc["title"],
            "text": sc["text"],
            "audio_path": str(out_mp3),
            "audio_dur": round(dur, 3),
            "scene_dur": round(dur + pad, 3),
            "start": round(total, 3),
        })
        total += dur + pad
        print(f"  {sc['id']:28s} | audio = {dur:5.2f} s | voice = {used_voice}")

    meta = {"total_dur": round(total, 3), "engine": "edge-tts (natural)", "scenes": timings}
    with open(AUDIO_DIR / "timings.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Total video duration: {total:.2f} s ({total/60:.2f} min)")


if __name__ == "__main__":
    asyncio.run(main())
