import requests
import pandas as pd
import time
from difflib import SequenceMatcher

def title_similarity(title1, title2):
    """Calculate similarity between two titles (0-1)"""
    return SequenceMatcher(None, title1.lower(), title2.lower()).ratio()

def search_paper_on_semantic_scholar(title, confidence_threshold=0.8):
    """
    Search for a paper on Semantic Scholar by title and get abstract
    Returns info about whether multiple matches were found
    """
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    
    params = {
        'query': title,
        'limit': 5,  # CHANGED: Get top 5 results to detect multiple matches
        'fields': 'title,abstract,year,authors,paperId'
    }
    
    try:
        response = requests.get(base_url, params=params)
        
        if response.status_code == 200:
            data = response.json()
            
            if data.get('data') and len(data['data']) > 0:
                results = data['data']
                num_results = len(results)
                
                # Take the first result
                paper = results[0]
                
                # Calculate similarity with our search title
                similarity = title_similarity(title, paper.get('title', ''))
                
                # Check if it's a good match
                is_confident_match = similarity >= confidence_threshold
                
                return {
                    'semantic_scholar_id': paper.get('paperId'),
                    'abstract': paper.get('abstract'),
                    'year': paper.get('year'),
                    'matched_title': paper.get('title'),
                    'similarity_score': similarity,
                    'num_results': num_results,  # NEW: How many results found
                    'multiple_matches': num_results > 1,  # NEW: Flag for multiple
                    'confident_match': is_confident_match,
                    'matched': True
                }
        
        return {
            'semantic_scholar_id': None,
            'abstract': None,
            'year': None,
            'matched_title': None,
            'similarity_score': 0.0,
            'num_results': 0,
            'multiple_matches': False,
            'confident_match': False,
            'matched': False
        }
    
    except Exception as e:
        print(f"Error querying Semantic Scholar: {e}")
        return {
            'semantic_scholar_id': None,
            'abstract': None,
            'year': None,
            'matched_title': None,
            'similarity_score': 0.0,
            'num_results': 0,
            'multiple_matches': False,
            'confident_match': False,
            'matched': False
        }

def enrich_with_semantic_scholar(anylogic_df, confidence_threshold=0.8):
    """
    Enrich AnyLogic dataset with abstracts from Semantic Scholar
    """
    print("Enriching dataset with Semantic Scholar abstracts...")
    print(f"Confidence threshold: {confidence_threshold}")
    
    enriched_data = []
    total = len(anylogic_df)
    matched_count = 0
    multiple_matches_count = 0
    low_confidence_count = 0
    
    for idx, row in anylogic_df.iterrows():
        print(f"\nProcessing {idx+1}/{total}:")
        print(f"  Title: {row['title'][:70]}...")
        
        # Query Semantic Scholar
        ss_data = search_paper_on_semantic_scholar(row['title'], confidence_threshold)
        
        # Log match status
        if ss_data['matched']:
            status_msg = f"  ✓ Match found"
            
            if ss_data['multiple_matches']:
                status_msg += f" ({ss_data['num_results']} results, using first)"
                multiple_matches_count += 1
            else:
                status_msg += f" (exact match)"
            
            if ss_data['confident_match']:
                status_msg += f" - Confidence: {ss_data['similarity_score']:.2f}"
            else:
                status_msg += f" - ⚠ Low confidence: {ss_data['similarity_score']:.2f}"
                low_confidence_count += 1
            
            print(status_msg)
            
            if ss_data['matched_title']:
                print(f"  Matched: {ss_data['matched_title'][:70]}...")
            
            matched_count += 1
        else:
            print(f"  ✗ No match found")
        
        # Combine data
        enriched_row = {
            'title': row['title'],
            'industry': row['industry'],
            'application_area': row['application_area'],
            'method': row['method'],
            'url': row['url'],
            'abstract': ss_data['abstract'],
            #'semantic_scholar_id': ss_data['semantic_scholar_id'],
            #'year': ss_data['year'],
            'matched_title': ss_data['matched_title'],
            #'similarity_score': ss_data['similarity_score'],
            #'num_results': ss_data['num_results'],
            #'multiple_matches': ss_data['multiple_matches'],
            #'confident_match': ss_data['confident_match'],
            'has_abstract': ss_data['matched'] and ss_data['abstract'] is not None
        }
        
        enriched_data.append(enriched_row)
        
        # Semantic Scholar API rate limit: 100 requests/5 minutes
        # Sleep 3 seconds between requests to be safe
        time.sleep(5)
    
    # Create final dataframe
    enriched_df = pd.DataFrame(enriched_data)
    enriched_df.to_csv('anylogic_with_abstracts.csv', index=False)
    
    # Detailed statistics
    print(f"\n{'='*70}")
    print(f"✓ ENRICHMENT COMPLETE!")
    print(f"{'='*70}")
    print(f"Total papers: {total}")
    print(f"Papers matched: {matched_count} ({matched_count/total*100:.1f}%)")
    print(f"Papers with abstracts: {enriched_df['has_abstract'].sum()} "
          f"({enriched_df['has_abstract'].sum()/total*100:.1f}%)")
    print(f"\nMatch details:")
    print(f"  - Multiple results found: {multiple_matches_count}")
    print(f"  - Single result found: {matched_count - multiple_matches_count}")
    print(f"  - Low confidence matches: {low_confidence_count}")
    print(f"  - No matches: {total - matched_count}")
    print(f"\nSaved to: anylogic_with_abstracts.csv")
    print(f"{'='*70}")
    
    return enriched_df

def review_matches(enriched_df, review_type='all'):
    """
    Review the quality of matches
    
    review_type: 'all', 'multiple', 'low_confidence', 'no_abstract'
    """
    print(f"\n=== REVIEWING {review_type.upper()} MATCHES ===\n")
    
    if review_type == 'all':
        subset = enriched_df
    elif review_type == 'multiple':
        subset = enriched_df[enriched_df['multiple_matches'] == True]
    elif review_type == 'low_confidence':
        subset = enriched_df[enriched_df['confident_match'] == False]
    elif review_type == 'no_abstract':
        subset = enriched_df[enriched_df['has_abstract'] == False]
    else:
        subset = enriched_df
    
    for idx, row in subset.iterrows():
        print(f"Paper {idx + 1}:")
        print(f"  Original: {row['title']}")
        if row['matched_title']:
            print(f"  Matched:  {row['matched_title']}")
            print(f"  Similarity: {row['similarity_score']:.2f}")
            print(f"  Results found: {row['num_results']}")
            print(f"  Has abstract: {row['has_abstract']}")
        else:
            print(f"  Status: No match")
        print()
    
    print(f"Total in review: {len(subset)}")

# Usage
if __name__ == "__main__":
    # Load AnyLogic data
    print("Loading dataset...")
    anylogic_df = pd.read_csv('anylogic_final_dataset.csv')
    print(f"Loaded {len(anylogic_df)} papers\n")
    
    # Enrich with Semantic Scholar
    enriched_df = enrich_with_semantic_scholar(
        anylogic_df, 
        confidence_threshold=0.8  # Adjust if needed (0.0-1.0)
    )
    
    # Overall Statistics
    print("\n=== DETAILED STATISTICS ===")
    print(f"Papers with abstracts: {enriched_df['has_abstract'].sum()}")
    print(f"Papers without abstracts: {(~enriched_df['has_abstract']).sum()}")
    print(f"Average similarity score: {enriched_df['similarity_score'].mean():.2f}")
    
    # Distribution of results
    print(f"\nNumber of search results distribution:")
    print(enriched_df['num_results'].value_counts().sort_index())
    
    # Preview papers with multiple matches
    multiple = enriched_df[enriched_df['multiple_matches'] == True]
    if len(multiple) > 0:
        print(f"\n=== PAPERS WITH MULTIPLE MATCHES ({len(multiple)}) ===")
        print(multiple[['title', 'matched_title', 'similarity_score', 
                       'num_results', 'has_abstract']].head(10))
    
    # Preview low confidence matches
    low_conf = enriched_df[enriched_df['confident_match'] == False]
    if len(low_conf) > 0:
        print(f"\n=== LOW CONFIDENCE MATCHES ({len(low_conf)}) ===")
        print(low_conf[['title', 'matched_title', 'similarity_score', 
                        'has_abstract']].head(10))
    
    # Uncomment to review specific types of matches
    # review_matches(enriched_df, 'multiple')
    # review_matches(enriched_df, 'low_confidence')
    # review_matches(enriched_df, 'no_abstract')