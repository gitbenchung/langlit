"""
Phonology module for Testlang (dummy language).

This is a **template** — copy it into your own language pack and
edit it to implement your language's phonological rules.

The module MUST export a single function:

    apply_phonology(s: str, *, to_surface: bool = True) -> str

This function is called by the Wordbuilder after morpheme
concatenation to convert an intermediate/underlying form into a
surface form.  The input string ``s`` is the raw concatenation of
morphemes (possibly containing special markers from your FST
grammar).  The returned string should be the pronounceable surface
form.

Quick-start
-----------
1. Copy this file into ``languages/<your_language>/phonology.py``.
2. Implement your rules inside ``apply_phonology()``.
3. In ``language.yaml``, set::

       phonology_module: "phonology"

   The app will import it automatically from your language pack
   directory.

If your language has **no** phonological alternations (surface form
== underlying form), you can leave this file as-is — it returns its
input unchanged.

Example rules you might implement
----------------------------------
- Vowel harmony
- Consonant voicing assimilation
- Nasal assimilation before stops
- Deletion of identical adjacent vowels
- Epenthesis to break illegal clusters

Each rule can be a small function called in sequence inside
``apply_phonology()``.  See an existing language pack's ``phonology.py``
for a full real-world example with BV/BC/AV/AC markers.
"""

from __future__ import annotations

import random
import re

def apply_phonology(s: str, *, to_surface: bool = True) -> str:

    """Apply phonological rules to convert underlying → surface form.

    Parameters
    ----------
    s : str
        The intermediate form produced by morpheme concatenation.
        May contain special markers, flags, etc. from your FST.
    to_surface : bool
        If True (default), strip any remaining internal markers
        and return a clean surface string.  If False, keep markers
        for debugging.

    Returns
    -------
    str
        The (optionally cleaned) surface form.

    Examples
    --------
    For Testlang this is an identity transform:

    >>> apply_phonology("awalken")
    'awalken'
    """
    # ----------------------------------------------------------------
    # TODO: Add your phonological rules here.
    #
    # A typical pattern is a pipeline of small rule functions:
    #
    #   s = rule_vowel_harmony(s)
    #   s = rule_nasal_assimilation(s)
    #   s = rule_cleanup_markers(s)
    #
    # Each function takes and returns a string.
    # ----------------------------------------------------------------
    # []  = any of these
    # () = what was the actual value
    # \1 = what what the thing captured by ()
    
    # DZ Voicing Optional Rule
    import pdb;pdb.set_trace() 
    s= re.sub(r"((?:(?<=['])|(?<=[iüua̠a]))ts\-(?:(?=[mns])|(?=[aeiouüa̠])))", lambda match: random.choice(["ts-", "dz-"]), s)
    
    # Glide Insert
       
    s= re.sub(r'h\-(?=u)', r'-y', s)
    
    s= re.sub(r'([aeouüa̠])\-(?=i|u)', r'\1y-',s)
    
    s= re.sub(r'i(?=-u)', r'-y', s)
     
    # Double I Deletion

    s= re.sub(r'i\-i', r'-i', s)

    #s= re.sub(r'i+i\-', r'', s)
    
    #s= re.sub(r'[i+]{4,}', r'', s)
    
    # Double Dental Stop Deletion
        
    s= re.sub(r'([nm])-\1',r'-\1',s)
    
    # Vowel / Nasal Adjacency Voicing k > g
    
    s= re.sub(r'(k\-(?=[aeioua̱ü])|k\-(?=[nm]))', r'g-',s)
    
    # Vowel / Nasal Adjacency Voicing p > b
    
    s= re.sub(r'(p\-(?=[aeioua̱ü])|p\-(?=[nm]))', r'b-',s)
    
    # Vowel / Nasal Adjacency Voicing t > d
    
    s= re.sub(r'(t\-(?=[aeioua̱ü])|t\-(?=[nm]))', r'd-',s)
    
    # Vowel / Nasal Adjacency Voicing ky > gy
    
    s= re.sub(r'(ky\-(?=[aeioua̱ü])|ky\-(?=[nm]))', r'gy-',s)
    
    # Vowel / Nasal Adjacency Voicing x_ > g_ | Avoid sx_ cluster
    
    s= re.sub(r'(?:(?<!s)x̱\-(?=[aeioua̱ü])|x̱\-(?=[nm]))', r'g̱-',s)
    
    # Vowel / Nasal Adjacency Voicing k_ > g_
    
    s= re.sub(r'(ḵ\-(?=[aeioua̱ü])|ḵ\-(?=[nm]))', r'g̱-',s)
    
    # Vowel / Nasal Adjacency Voicing kw > gw
    
    s= re.sub(r'(kw\-(?=[aeioua̱ü])|kw\-(?=[nm]))', r'gw-',s)
      
    # Epenthesis, Unvoiced Uvular Trigger
    
    s= re.sub(r'(?<=[x̱g̱])\-i', r'-ai', s)
    
    # Epenthesis, Voiced Uvular Trigger Diphthongization
    
    s= re.sub(r'((?<=([g̱x̱]))(?=it)|(?=i)\-)', r'\1a',s)
    
    # SimHiatus ch/ts/ts' + sm > epenthesis /i/
    
    s= re.sub(r"(?:(?<=ch|ts|dz)|(?<=ts'))-sm\b", r"-i\g<0>", s)
    
    # Double Fricative Deletion
        
    s= re.sub(r's-s', r'-s', s)
    
    s= re.sub(r"(?:(?<=ch|ts)|(?<=ts'))-s", r"-", s)
    
    s= re.sub(r'ł-ł', r'-ł', s)

    # Double Dental Stop Deletion

    s= re.sub(r't-t', r'-t', s)
    
    # L-Barred L Deletion Optional Rule
      
    s= re.sub(r'l-ł', lambda match: random.choice(['l-ł','-ł']), s)
    
    # Multi-Irregular Root Rule

    interrupt_glottal_i1= ["i'i", "ii'", "i'"]
    interrupt_glottal_i2= ["i'i", "i'"]
      
    s= re.sub(r"i'i(?:(?=(?:ts\-|dz\-)|l\-|ł\-))", lambda match: random.choice(interrupt_glottal_i1), s)
    
    s= re.sub(r"i'i(?:(?=(?:ts\-|dz\-)(?=[nm])))", lambda match: random.choice(interrupt_glottal_i2), s)
    
    interrupt_glottal_a1= ["a'a", "aa'", "a'"]
    interrupt_glottal_a2= ["a'a", "a'"]
    
    s= re.sub(r"a'a(?=(?:ḵ\-|x̱\-|g̱\-|ẅ\-|ł\-|[mtdysuanm]\-))", lambda match: random.choice(interrupt_glottal_a2), s)
    
    s= re.sub(r"a'a(?=(?:\-t|(?:ḵ\-|x̱\-|ẅ\-|[mtdy]\-)))", lambda match: random.choice(interrupt_glottal_a1), s)

    interrupt_glottal_o1= ["o'o", "o'"]
    
    s= re.sub(r"o'o(?:(?=([nm]).*))", lambda match: random.choice(interrupt_glottal_o1), s)
    
    # Clean Up Rule - Remove all +
    
    s= re.sub(r"\-", r"",s)
    
    return s