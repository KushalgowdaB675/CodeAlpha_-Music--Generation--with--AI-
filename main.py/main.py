from data_collection.collect_midi import load_midi_files
from preprocessing.preprocess import midi_to_notes
from training.train import train_model
from generation.generate_music import generate_music

if __name__ == "__main__":
    # Step 1: Collect data
    midi_files = load_midi_files()
    print(f"Loaded {len(midi_files)} MIDI files")

    # Step 2: Preprocess
    notes = []
    for file in midi_files:
        notes.extend(midi_to_notes(file))
    print(f"Extracted {len(notes)} notes")

    # Step 3: Train
    train_model(notes)

    # Step 4: Generate new music
    generate_music()
