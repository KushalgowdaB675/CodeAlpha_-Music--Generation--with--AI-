import pickle
import numpy as np
from music21 import stream, note, chord, instrument
from tensorflow.keras.models import load_model

def generate_music(length=200):
    model = load_model("music_model.h5")
    with open("note_mappings.pkl", "rb") as f:
        note_to_int, pitchnames = pickle.load(f)

    int_to_note = {num: note for note, num in note_to_int.items()}
    start = np.random.randint(0, len(pitchnames)-1)
    pattern = [note_to_int[note] for note in pitchnames[start:start+100]]

    prediction_output = []

    for _ in range(length):
        input_seq = np.reshape(pattern, (1, len(pattern), 1)) / float(len(pitchnames))
        prediction = model.predict(input_seq, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        pattern.append(index)
        pattern = pattern[1:]

    # Convert back to MIDI
    offset = 0
    output_notes = []
    for element in prediction_output:
        if "." in element or element.isdigit():
            chord_notes = [note.Note(int(n)) for n in element.split('.')]
            for n in chord_notes:
                n.storedInstrument = instrument.Piano()
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(element)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp="generated_music.mid")
    print("Generated music saved as 'generated_music.mid'")

