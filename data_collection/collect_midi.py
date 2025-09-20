import glob

def load_midi_files(path="midi_data/*.mid"):
    """Load all MIDI file paths"""
    return glob.glob(path)

if __name__ == "__main__":
    midi_files = load_midi_files()
    print(f"Found {len(midi_files)} MIDI files")

