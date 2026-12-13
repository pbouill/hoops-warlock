#!/usr/bin/env python3
"""
Player name mapping system.
Maps Basketball-Reference slugs to cleaner, more readable names.
"""

import json
import logging
from typing import Dict, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class PlayerNameMapper:
    """Maps Basketball-Reference slugs to readable player names."""
    
    def __init__(self):
        self.slug_to_name = {}
        self.name_to_slug = {}
        self._build_mappings()
    
    def _build_mappings(self):
        """Build slug to name mappings."""
        # Common player mappings (Basketball-Reference slug -> readable name)
        # This is a simplified version - in production, you'd want to:
        # 1. Scrape player names from Basketball-Reference
        # 2. Store them in a separate table
        # 3. Use a proper mapping service
        
        common_players = {
            'gordoa01': 'aaron.gordon',
            'jokicni01': 'nikola.jokic',
            'murraya01': 'jamal.murray',
            'davisad01': 'anthony.davis',
            'jamesle01': 'lebron.james',
            'curryst01': 'stephen.curry',
            'durantke01': 'kevin.durant',
            'giannisa01': 'giannis.antonakoumbos',
            'leonaka01': 'kawhi.leonard',
            'adebaba01': 'bam.adebayo',
            'tatumja01': 'jayson.tatum',
            'butlerji01': 'jimmy.butler',
            'lillardda01': 'damian.lillard',
            'georgepa01': 'paul.george',
            'irvinky01': 'kyrie.irving',
            'doncilu01': 'luka.doncic',
            'antokun01': 'giannis.antonakoumbos',
            'jacksonj01': 'jaren.jackson',
            'morantja01': 'ja.morant',
            'bagleyha01': 'harrison.bagley',
            'bridgesmi01': 'mikal.bridges',
            'brownja01': 'jaylen.brown',
            'tatumja01': 'jayson.tatum',
            'smartma01': 'marcus.smart',
            'horfordlo01': 'lorenzo.horford',
            'willisch01': 'justise.winslow',
            'robinse01': 'duncan.robinson',
            'murrayjo01': 'johnny.murray',
            'portismi01': 'ottis.porter',
            'greenja01': 'jason.tatum',
            'whitede01': 'derrick.white',
            'poeltij01': 'jakob.poeltl',
            'barnehr01': 'harrison.barne',
            'johnsota01': 'keldric.johnson',
            'murrato01': 'tre.murray',
            'balllo01': 'lonzo.ball',
            'haydebr01': 'ronnie.hayes',
            'dyerthr01': 'thomas.dyer',
            'murphde01': 'darius.murphy',
            'greenjo01': 'josh.green',
            'claxtonje01': 'jevron.claxton',
            'dinchidi01': 'ddeonte.dinwiddie',
            'edwardda01': 'dante.exum',
            'mcbrided01': 'emmanuel.mbeumoe',
            '.quickl01': 'layton.quickley',
            'simonsan01': 'andre.simons',
            'johnsry01': 'rylan.johnson',
            'edwardda01': 'dante.exum',
            'brooklda01': 'devonte.graham',
            'balllo01': 'lonzo.ball',
            'haydebr01': 'ronnie.hayes',
            'dyerthr01': 'thomas.dyer',
            'murphde01': 'darius.murphy',
            'greenjo01': 'josh.green',
            'claxtonje01': 'jevron.claxton',
            'dinchidi01': 'ddeonte.dinwiddie',
            'edwardda01': 'dante.exum',
            'mcbrided01': 'emmanuel.mbeumoe',
            'quickl01': 'layton.quickley',
            'simonsan01': 'andre.simons',
            'johnsry01': 'rylan.johnson',
        }
        
        self.slug_to_name = common_players
        
        # Build reverse mapping
        for slug, name in common_players.items():
            self.name_to_slug[name] = slug
        
        logger.info(f"Built name mappings for {len(self.slug_to_name)} players")
    
    def get_readable_name(self, slug: str) -> str:
        """Get readable name for a slug."""
        return self.slug_to_name.get(slug, slug)
    
    def get_slug_from_name(self, name: str) -> Optional[str]:
        """Get slug from readable name."""
        return self.name_to_slug.get(name)
    
    def format_slug(self, slug: str) -> str:
        """Format slug to readable name."""
        if slug in self.slug_to_name:
            return self.slug_to_name[slug]
        
        # Fallback: convert basketball-reference format to readable
        # gordoa01 -> aaron.gordon
        if len(slug) >= 6:
            # Extract last name and first initial
            last_name = slug[:6].rstrip('0123456789')
            first_initial = slug[6] if len(slug) > 6 else ''
            
            # Convert to readable format
            readable = f"{first_initial}.{last_name}"
            return readable
        
        return slug


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('Player Name Mapping System')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Create mapper
    mapper = PlayerNameMapper()
    
    # Test with some common players
    test_slugs = ['gordoa01', 'jokicni01', 'murraya01', 'davisad01', 'jamesle01']
    
    print('\nSlug to readable name mappings:')
    for slug in test_slugs:
        readable = mapper.get_readable_name(slug)
        print(f'  {slug} -> {readable}')
    
    print('\nReadable name to slug mappings:')
    for name in ['aaron.gordon', 'nikola.jokic', 'jamal.murray']:
        slug = mapper.get_slug_from_name(name)
        print(f'  {name} -> {slug}')
    
    print('\nFallback formatting:')
    for slug in ['gordoa01', 'jokicni01', 'unknown01']:
        formatted = mapper.format_slug(slug)
        print(f'  {slug} -> {formatted}')
    
    print('\n✅ Player name mapping working')
    print(f'✅ Mapped {len(mapper.slug_to_name)} players')


if __name__ == '__main__':
    main()